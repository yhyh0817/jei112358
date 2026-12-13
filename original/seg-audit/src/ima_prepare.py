"""Independent-mask training and held-out panel QC for IMA++. No original image or mask redistribution."""
from pathlib import Path
import numpy as np,cv2,zipfile,hashlib,csv,itertools,sys,json,collections,time
from common import save,dump
cv2.setNumThreads(1);root=Path('data/ima');dest=Path('cache/ima');dest.mkdir(exist_ok=True);side=160

def read(f):
    with open(root/(f+'.csv'),encoding='utf-8-sig') as h:return list(csv.DictReader(h))

def thumb(k):
    file=root/'thumb'/(k+'.jpg');img=cv2.imdecode(np.frombuffer(file.read_bytes(),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert img is not None and max(img.shape[:2])<=256;return img

def dhash(x):
    gray=cv2.resize(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    def one(y):
        v=cv2.dct(np.ascontiguousarray(y))[:8,:8].reshape(-1);return int.from_bytes(np.packbits(v>np.median(v)).tobytes(),'little')
    return [one(np.rot90(z,k))for z in (gray,gray[:,::-1]) for k in range(4)]

def panel():
    M={r['isic_id']:r for r in read('img_metadata')};rows=read('seg_metadata_multiannotator_subset');allm=read('seg_metadata');T=sorted(set(r['ISIC_id'] for r in rows));A=Path('protocol/ima_pool.txt').read_text().splitlines();assert not set(A)&set(T)
    alltrain=set(A);meta={r['ISIC_id']:r for r in allm if r['ISIC_id'] in alltrain}
    attrs=('patient_id','lesion_id');seen={c:{M[i][c] for i in T if M[i][c]} for c in attrs};mhash={r['mask_md5'] for r in rows}
    for k in A:
        assert all(M[k][c] not in seen[c]for c in attrs) and meta[k]['mask_md5'] not in mhash
        assert meta[k]['skill_level']=='S1' and meta[k]['tool']=='T1'
    print('split checks',len(T),len(A));vectors=[];qc=[];exact=set();testvectors=[];kept=[];notes=[];test_dup=[];case_seen={c:set()for c in attrs}
    for j,k in enumerate(T+A):
        split='test' if j<len(T) else 'train';raw=thumb(k);h,w=raw.shape[:2];xm=int(M[k]['pixels_x']);ym=int(M[k]['pixels_y']);a=abs((w/h)/(xm/ym)-1);hashes=dhash(raw);img=cv2.resize(raw,(side,side),interpolation=cv2.INTER_AREA)[:,:,::-1];sha=hashlib.sha256(img.tobytes()).hexdigest();keep=True;dup=False
        if split=='test':
            dup=sha in exact or any(M[k][c] in case_seen[c]for c in attrs if M[k][c]);exact.add(sha);test_dup.append(dup);testvectors.append(hashes);[case_seen[c].add(M[k][c]) for c in attrs if M[k][c]]
        else:
            if j==len(T):dbase=np.array(testvectors,np.uint64).ravel();assert dbase.shape==(2394*8,)
            distance=int(np.bitwise_count(np.bitwise_xor(dbase,np.uint64(hashes[0]))).min());near=distance<=5;dup=sha in exact;keep=not near and not dup and a<=.01;notes.append((k,distance,int(dup),a,keep))
            if keep and len(kept)<2048:kept.append(k);exact.add(sha)
        qc.append(dict(id=k,role=split,height=h,width=w,aspect_error=a,exact_or_subject_dup=int(dup),patient_known=int(bool(M[k]['patient_id'])),lesion_known=int(bool(M[k]['lesion_id'])),hash=sha,eligible=int(keep and a<=.01)))
    save('ima_image_qc',qc);save('ima_train_distance',[dict(id=k,min_distance=dist,exact=d,aspect_error=a,eligible=int(ok),selected=int(k in kept)) for k,dist,d,a,ok in notes]);assert len(kept)==2048
    assert len(set(r['hash']for r in qc if r['id'] in kept))==2048
    print('T',len(T),'dup known',sum(test_dup),'train candidates left',sum(q[-1]for q in notes),'held-out min hamming distance',min(x[1]for x in notes if x[0] in kept),'mismatch',sum(r['aspect_error']>.01 for r in qc if r['role']=='test'))
    T0=[q['id']for q in qc if q['role']=='test' and q['eligible']];Path('protocol/ima_train.txt').write_text('\n'.join(kept)+'\n');Path('protocol/ima_test.txt').write_text('\n'.join(T0)+'\n')
    np.savez(dest/'ids.npz',ids=T0,train=kept,duplicate=[test_dup[T.index(k)]for k in T0]);return kept,T0

def prepare():
    ids=np.load(dest/'ids.npz');A=ids['train'].tolist();T=ids['ids'].tolist();M={r['isic_id']:r for r in read('img_metadata')};table=collections.defaultdict(list);ts=time.perf_counter()
    for r in read('seg_metadata'):
        if r['tool'] in ('T1','T2','T3'):table[r['ISIC_id']].append(r)
    with zipfile.ZipFile(root/'segs.zip') as z:
        loc={Path(k).name:k for k in z.namelist() if k.endswith('.png') and not Path(k).name.startswith('._')};print('masks',len(loc),list(loc)[:2]);quality=[]
        for spl,S in [('train',A),('test',T)]:
            arrX=[];masks=[];info=[];ix=[];hv=[]
            for j,k in enumerate(S):
                raw=thumb(k);img=cv2.resize(raw,(side,side),interpolation=cv2.INTER_AREA)[:,:,::-1];arrX.append(img);assert len(table[k])>=1
                for r in sorted(table[k],key=lambda r:(r['annotator'],r['tool'],r['seg_filename'])):
                    b=z.read(loc[r['seg_filename']]);mask=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION);assert mask is not None;h,w=mask.shape;ratio=abs(w/h/(int(M[k]['pixels_x'])/int(M[k]['pixels_y']))-1);valid=ratio<=.01
                    val=int(mask.max());x=cv2.resize(mask*255 if val<=1 else mask,(side,side),interpolation=cv2.INTER_AREA);y=np.array(x>=128,np.uint8);d=hashlib.md5(b).hexdigest()==r['mask_md5']
                    quality.append(dict(split=spl,id=k,reader=r['annotator'],tool=r['tool'],native_height=h,native_width=w,ratio_error=ratio,maxval=val,area=y.sum(),valid=int(valid),file_md5_equal=int(d)))
                    if not valid:
                        if spl=='train':raise ValueError(('train aspect check',k,ratio))
                        continue
                    masks.append(y);ix.append(j);info.append((r['annotator'],r['tool'],r['skill_level'],r['seg_filename']));hv.append(hashlib.sha256(y.tobytes()).hexdigest())
                if (j+1)%250==0:print(spl,j+1,len(masks),round(time.perf_counter()-ts,2))
            X=np.stack(arrX);Y=np.stack(masks);assert len(X)==len(S)
            if spl=='train':
                assert len(X)==len(Y) and np.array_equal(ix,np.arange(2048));train_sha=set(hv)
            else:print('identical resized masks across train/test',len(set(hv)&train_sha));assert not set(hv)&train_sha
            np.savez(dest/(spl+'.npz'),x=X,y=Y,ids=S,item=ix,meta=info,mask_sha=hv)
            print('prepared',spl,X.shape,Y.shape,'empty',np.sum(Y.sum((1,2))==0),'full',np.sum(Y.sum((1,2))==side*side));save('ima_mask_qc',quality)
    print('md5 of original png bytes match rate',np.mean([q['file_md5_equal']for q in quality]),'rejected',sum(q['valid']==0 for q in quality),'elapsed',time.perf_counter()-ts)

def inspect_examples():
    for spl in ('train','test'):
        z=dict(np.load(dest/(spl+'.npz')));pics=[];idx=np.random.default_rng(131461).choice(len(z['ids']),size=12,replace=False)
        for i in idx:
            x=z['x'][i][:,:,::-1].copy();q=np.where(z['item']==i)[0]
            for l,r in enumerate(q):
                y=z['y'][r];cs,_=cv2.findContours(y,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(x,cs,-1,[(0,255,255),(252,255,0),(255,160,20),(230,40,230),(40,215,20)][l%5],1,cv2.LINE_AA)
            pics.append(x)
        montage=np.vstack([np.hstack(pics[k:k+4]) for k in range(0,12,4)]);(dest/('qc_'+spl+'.png')).write_bytes(cv2.imencode('.png',montage)[1].tobytes())
if __name__=='__main__':
    for job in sys.argv[1:]:{'split':panel,'masks':prepare,'qc':inspect_examples}[job]()


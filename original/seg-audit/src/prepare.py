"""Dataset decoders. Never use test delineations to localize the input crop."""
import io,tarfile,collections,zipfile,re,hashlib,time,sys,csv
from pathlib import Path
import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)

def decode(blob,mode=1):
    img=cv2.imdecode(np.frombuffer(blob,np.uint8),mode)
    assert img is not None
    return img

def boundary(labels):
    b=np.zeros_like(labels,np.uint8)
    b[:-1]|=(labels[1:]!=labels[:-1]);b[:,:-1]|=(labels[:,1:]!=labels[:,:-1]);b[:-1,:-1]|=(labels[1:,1:]!=labels[:-1,:-1]);return b

def read_seg(b):
    header,body=b.split(b'data\n',1);head=dict(s.split(' ',1) for s in header.decode().splitlines())
    assert head['flipflop']=='0' and head['invert']=='0'
    h,w=map(int,(head['height'],head['width']))
    seg,yy,a,z=np.fromstring(body,dtype=np.int32,sep=' ').reshape(-1,4).T
    order=np.argsort(w*yy+a);a=yy[order]*w+a[order];z=yy[order]*w+z[order]
    assert (a[1:]==z[:-1]+1).all() and a[0]==0 and z[-1]==h*w-1
    labels=np.repeat(seg[order],z-a+1).reshape(h,w)
    assert labels.max()<int(head['segments'])
    return boundary(labels),head['user'],head['image']

def bsds():
    seen=set();files={};cache=Path('cache/bsds'); cache.mkdir(exist_ok=True,parents=True)
    with tarfile.open('data/natural_images.tgz') as t:
        for f in t:
            if not f.name.endswith('.jpg'):continue
            k=Path(f.name).stem; split=Path(f.name).parent.name
            im=decode(t.extractfile(f).read())[:,:,::-1]; digest=hashlib.sha256(im.tobytes()).hexdigest(); assert digest not in seen;seen.add(digest)
            files[k]={'x':np.ascontiguousarray(im),'split':split,'gray':{},'color':{}}
    with tarfile.open('data/natural_human.tgz') as t:
        for f in t:
            if not f.name.endswith('.seg'):continue
            b,r,k=read_seg(t.extractfile(f).read()); mode=f.name.split('/')[-3]; d=files[k]; assert b.shape==d['x'].shape[:2]
            assert f.name.split('/')[-2]==r and Path(f.name).stem==k and r not in d[mode];d[mode][r]=b
    tr=[]; ty=[]; splitids=collections.defaultdict(list)
    for k,d in sorted(files.items()):
        splitids[d['split']].append(k)
        out=dict(x=d['x'],split=d['split'])
        for mode in ('color','gray'):
            rr=sorted(d[mode]);out[mode]=np.array([d[mode][r] for r in rr]);out['r_'+mode]=np.array(rr)
        if d['split']=='train':
            x=out['x']; y=np.mean([cv2.dilate(b,np.array([[0,1,0],[1,1,1],[0,1,0]],np.uint8)) for b in out['color']],axis=0)
            if x.shape[0]>x.shape[1]:x=np.rot90(x);y=np.rot90(y)
            assert x.shape==(321,481,3)
            tr.append(x[:320,:480]);ty.append(y[:320,:480])
        np.savez_compressed(cache/(k+'.npz'),**out)
    assert len(tr)==200 and len(splitids['test'])==100
    np.savez(cache/'train.npz',x=np.array(tr),y=np.array(ty,np.float32)[:,:,:,None],ids=splitids['train'])
    for key,v in splitids.items():Path(f'protocol/bsds_{key}.txt').write_text('\n'.join(v)+'\n')
    print('bsds',len(files),len(tr),len(splitids['test']),len(seen))

def pap():
    import duckdb as db
    folder=Path('cache/pap');folder.mkdir(exist_ok=True,parents=True)
    q=db.sql("select path, bytes from 'data/pap_sidecar.parquet' where regexp_matches(path,'RET[0-9]{3}O[DS]_(cup|disc)_exp[12]\.txt$')").fetchall()
    contours={Path(k).stem:np.loadtxt(io.BytesIO(v)) for k,v in q}; assert len(q)==len(contours)==1952
    ds={};origins=[];hashes=set();crop=1920;side=320
    for split in ('validation','test','train'):
        f=Path('data/pap_'+split+'.parquet');assert f.exists()
        rows=db.sql("select source_paths[1], image.bytes from '"+str(f.as_posix())+"' order by source_paths[1]")
        while True:
            lst=rows.fetchmany(16)
            if not lst:break
            for path,blob in lst:
                k=Path(path).stem; assert re.fullmatch(r'RET\d{3}O[DS]',k) and k not in ds
                im=decode(blob); h,w=im.shape[:2];assert (h,w)==(1934,2576);x0=(w-crop)//2;y0=(h-crop)//2
                rgb=cv2.resize(im[y0:y0+crop,x0:x0+crop],(side,side),interpolation=cv2.INTER_AREA)[:,:,::-1]; digest=hashlib.sha256(rgb.tobytes()).hexdigest();assert digest not in hashes;hashes.add(digest)
                ys=np.zeros((2,side,side,2),np.uint8)
                for t,target in enumerate(('disc','cup')):
                    for r in range(2):
                        xy=contours[f'{k}_{target}_exp{r+1}']-1-[x0,y0]
                        assert xy.min()>=0 and xy.max()<crop
                        mask=np.zeros((crop,crop),np.uint8);cv2.fillPoly(mask,[np.rint(xy).astype(np.int32)],255)
                        ys[r,:,:,t]=cv2.resize(mask,(side,side),interpolation=cv2.INTER_AREA)>=128
                assert np.all(ys.sum((1,2))>0);ds[k]=(rgb,ys);origins.append((k,split,digest))
        print('read',split,len(ds))
    ids=sorted(ds);assert len(ds)==488
    persons=sorted(set(k[:6] for k in ids));assert len(persons)==244 and all(p+'OD' in ds and p+'OS' in ds for p in persons)
    kfold={p:i%4 for i,p in enumerate(np.random.default_rng(20261212).permutation(persons))}
    with open('protocol/pap_folds.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(('eye','mirror_file','image_sha256','fold'));w.writerows((k,s,d,kfold[k[:6]]) for k,s,d in sorted(origins))
    np.savez(folder/'all.npz',x=np.array([ds[k][0] for k in ids]),y=np.array([ds[k][1] for k in ids]),ids=ids,fold=np.array([kfold[k[:6]] for k in ids]))
    print('papila',len(persons),len(hashes),collections.Counter(kfold.values()))
if __name__=='__main__':
    for name in sys.argv[1:]:{'pap':pap,'bsds':bsds}[name]()

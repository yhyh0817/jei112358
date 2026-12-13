import numpy as np,cv2,zipfile,itertools,re,collections,time,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from common import save,dump
from geometry import envelope
from certificate import endpoints,dual_bound,proof_multi,flip_multi
cv2.setNumThreads(1)

def read_one(k):
    masks=[];colors=[];box=[]
    for r in range(1,7):
        raw=files[k][r];img=cv2.imdecode(np.frombuffer(z.read(raw),np.uint8),cv2.IMREAD_GRAYSCALE);x,y,w,h=cv2.boundingRect(img);box.append((x,y,x+w,y+h));masks.append(img);colors.extend(np.unique(img[y:y+h,x:x+w]).tolist())
    assert len({m.shape for m in masks})==1
    x,y=np.min(box,0)[:2];a,b=np.max(box,0)[2:];arr=np.stack([m[y:b,x:a] for m in masks]);data=[];areas=[];overlaps=[]
    for t in [64,190]:
        fg=(arr>=t).astype(np.uint8);size=fg.sum((1,2)).astype(float);inter=np.array([[cv2.countNonZero(cv2.bitwise_and(p,q)) for q in fg] for p in fg],float);den=size[:,None]+size;dc=np.divide(2*inter,den,out=np.ones_like(inter),where=den>0)
        data.append(dc);areas.append(size);overlaps.append(inter)
    return (np.stack(data),np.stack(areas),np.stack(overlaps),set(colors))

def prepare():
    global z,files
    z=zipfile.ZipFile('data/riga_masks.zip');files=collections.defaultdict(dict)
    for path in z.namelist():
        m=re.fullmatch(r'RIGA_preprocessed/(.+/image\d+)-([1-6])\.png',path)
        if m:files[m[1]][int(m[2])]=path
    assert all(len(x)==6 for x in files.values());ids=sorted(files);sites=[i.split('/')[0] for i in ids];out=[];t=time.time()
    with ThreadPoolExecutor(3) as pool:
        for j,x in enumerate(pool.map(read_one,ids)):
            out.append(x)
            if j%100==0:print('riga',j,round(time.time()-t,1))
    dc,areas,overlaps=[np.stack([x[k] for x in out],axis=1) for k in range(3)];colors=sorted(set().union(*[x[3] for x in out]));assert set(colors)<=set([0,127,254,255]);assert len(ids)==745
    np.savez_compressed('results/scores/riga.npz',dice=dc,area=areas,overlap=overlaps,ids=ids,site=sites)
    print('decoded',collections.Counter(sites),colors,'empty',np.sum(areas==0,axis=(1,2)))

def make_nom(sites,m):
    nom=np.zeros(len(sites),int);rr=np.random.default_rng(612337)
    for s in sorted(set(sites)):
        idx=np.flatnonzero(sites==s);nom[idx]=rr.permutation(np.arange(len(idx))%m)
    return nom

def main():
    if not Path('results/scores/riga.npz').exists():prepare()
    z=np.load('results/scores/riga.npz');dc=z['dice'];A=z['area'];C=z['overlap'];ids=z['ids'];site=z['site'];groups=sorted(set(site));perms=list(itertools.combinations(range(6),2));rows=[];witness={};quality=[]
    for t,obj in enumerate(['disc','cup']):
        # Primary: retain every decodable mask. Sensitivity excludes any zero-area or discordant (any pair below .25) slot for that object only.
        good=(A[t].min(1)>0)&(dc[t].min((1,2))>=.25)
        for s in groups:
            idx=site==s;quality.append(dict(target=obj,site=s,n=idx.sum(),empty=int((A[t,idx]==0).any(1).sum()),discordant=int((~good&idx).sum()),all_pairs_median=np.median(dc[t,idx][:,np.triu_indices(6,1)[0],np.triu_indices(6,1)[1]])))
        for subset,mask in [('all',np.ones(len(site),bool)),('screen',good)]:
            sites=site[mask];nom=make_nom(sites,4);ii=np.arange(len(nom));n=len(nom);witness[f'{t}_{subset}_mask']=mask;witness[f'{t}_{subset}_nom']=nom
            for a,b in perms:
                refs=np.array([r for r in range(6) if r not in (a,b)]);v=(dc[t,mask,a]-dc[t,mask,b])[:,refs];scoreA=dc[t,mask,a][:,refs];scoreB=dc[t,mask,b][:,refs];name=f'{t}_{subset}_{a}_{b}'
                gl=[];gh=[];low=np.zeros(n,int);hi=low.copy()
                for s in groups+['global','stratified']:
                    idx=np.flatnonzero(sites==s) if s not in ('global','stratified') else ii;q=np.bincount(nom[idx],minlength=4);n0=len(idx);d=v[idx];u=d.mean(0);keys=dict(target=obj,subset=subset,site=s,n=n0,a=a+1,b=b+1,reference_slots='-'.join(str(x+1) for x in refs),loads='-'.join(map(str,q)))
                    if s!='stratified':
                        l,h,lx,hx=endpoints(d,q);dual_bound(d,lx);dual_bound(d,hx,True)
                        if s!='global':low[idx]=lx;hi[idx]=hx;gl.append(l);gh.append(h)
                        if s=='global':lo0=l;hi0=h;witness[name+'_lo_global']=lx;witness[name+'_hi_global']=hx
                    else:
                        l=sum(gl);h=sum(gh);assert lo0-1e-7<=l and hi0+1e-7>=h
                        assert abs(d[ii,low].sum()-l)<1e-8 and abs(d[ii,hi].sum()-h)<1e-8
                        witness[name+'_lo_strata']=low;witness[name+'_hi_strata']=hi
                    l/=n0;h/=n0;stable_readers=int(u.min()>1e-10 or u.max()<-1e-10);rev=int(l<-1e-10 and h>1e-10)
                    rows.append(dict(**keys,mean=d.mean(),nominal=d[np.arange(n0),nom[idx]].mean(),min_reader=u.min(),max_reader=u.max(),unanimous=stable_readers,low=l,high=h,width=h-l,free_low=d.min(1).mean(),free_high=d.max(1).mean(),unpaired_low=(scoreA[idx].min(1)-scoreB[idx].max(1)).mean(),unpaired_high=(scoreA[idx].max(1)-scoreB[idx].min(1)).mean(),reverse=rev,unanimous_flip=int(rev*stable_readers),both_001=int(l<-.001 and h>.001),both_005=int(l<-.005 and h>.005)))
            sub=[x for x in rows if x['subset']==subset and x['target']==obj and x['site']=='stratified'];print(obj,subset,n,'reversals',sum(x['reverse'] for x in sub),'unanimous flips',sum(x['unanimous_flip']for x in sub),'median width',np.median([x['width'] for x in sub]))
    save('riga',rows);save('riga_quality',quality);np.savez_compressed('results/witnesses/riga.npz',**witness)
if __name__=='__main__':main()

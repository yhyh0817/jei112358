"""Construct one isolated, anonymous count packet per two-source exclusion.
This is the private writer. No held-out mask coordinates or identifiers exported.
"""
from pathlib import Path
import numpy as np,itertools,time,sys,zipfile,cv2
from public_two import ROOT,make,nominal,TIERS
from common import read
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)

def hist(A,B,R,H):
    code=A.astype(np.uint8)+2*B.astype(np.uint8)+4*R.astype(np.uint8)+8*H.astype(np.uint8)
    return np.bincount(code.ravel(),minlength=16).reshape(2,8)

def pap():
    from score_pap import folded,PAIRS
    z=np.load('cache/pap/all.npz');ids=z['ids'];y=z['y'].transpose(0,1,4,2,3).astype(bool);nom=np.repeat(nominal(244,20261212),2);acc=np.empty((12,488,2,8),np.int64)
    for f in range(4):
        ix,p=folded(ids,z['fold'],f);pred=p.mean(0,dtype=np.float32)>=.5;del p
        for k,i in enumerate(ix):
            for t,j in itertools.product(range(2),range(6)):
                a,b=PAIRS[j];acc[6*t+j,i]=hist(pred[k,a,t],pred[k,b,t],y[i,nom[i],t],y[i,1-nom[i],t])
        print('counts PAPILA',f)
    return {j:v.reshape(244,2,2,8)for j,v in enumerate(acc)}

def riga():
    z=np.load('results/scores/riga.npz');sites=z['site'];ids=z['ids'];fp=zipfile.ZipFile('data/riga_masks.zip');out={}
    def one(job):
        i,q=job;masks=[cv2.imdecode(np.frombuffer(fp.read(f'RIGA_preprocessed/{ids[i]}-{j}.png'),np.uint8),cv2.IMREAD_GRAYSCALE) for j in (1,2,3+q,4-q)]
        box=np.array([cv2.boundingRect(m) for m in masks]);x,y=box[:,:2].min(0);X,Y=(box[:,:2]+box[:,2:]).max(0);M=np.stack([m[y:Y,x:X] for m in masks]);total=masks[0].size
        counts=np.stack([hist(*(M>=t)) for t in (64,190)]);counts[:,0,0]+=total-M[0].size;return counts
    for j,site in enumerate(sorted(set(sites))):
        ids1=np.flatnonzero(sites==site);nom=nominal(len(ids1),20261212)
        with ThreadPoolExecutor(2) as pool:arr=np.stack(list(pool.map(one,zip(ids1,nom))))
        for t in range(2):out[12+3*t+j]=arr[:,t,None]
        print('counts RIGA',site,len(ids1))
    fp.close();return out

def ima():
    from ima_eval import pair_panels,PAIRS
    z=dict(np.load('results/scores/ima.npz'));pred=np.unpackbits(np.load('cache/ima/main_predictions.npz')['pred'],axis=-1);ref=np.load('cache/ima/test.npz')['y'].reshape(-1,160*160);out={}
    for j,(key,d,m,I,ids,refs) in enumerate(pair_panels(z)):
        nom=nominal(len(ids),20261212);a,b=PAIRS[j%6];out[j]=np.stack([hist(pred[i,a],pred[i,b],ref[rr[n]],ref[rr[1-n]])for n,i,rr in zip(nom,ids,refs)])[:,None]
    return out

def export(family,variant,tag='counts',subset='all'):
    out=ROOT/(family+'_'+tag);out.mkdir(exist_ok=True);cache=Path('cache')/('public_hist_'+family+'.npz')
    if not cache.exists():
        banks={**pap(),**riga()} if family=='pilot' else ima();np.savez_compressed(cache,**{str(i):v for i,v in banks.items()})
    bank=dict(np.load(cache));nr=0
    for j,(key,g,l,u,s,H) in enumerate(make(family)):
        if key['flip'] or key['tie'] or (subset!='all' and j!=int(subset)):continue
        path=ROOT/(family+'_refined')/f'{j}.npz'
        if variant!='strong' or not path.exists():path=ROOT/(family+'_'+variant)/f'{j}.npz'
        with np.load(path) as f:known=np.isfinite(f['released']);S=f['S'];price=f['price'];assert np.array_equal(f['s'],s) and np.array_equal(f['released'][known],g[known])
        arr=bank[str(key['idx'])];base=arr.sum(2);backup=arr[:,:,1].copy();level=TIERS.index(key['tier']);area=backup.sum(2) if level>=1 else np.full(base.shape[:2],-1,int);overlap=backup[:,:,4:].sum(2) if level>=2 else np.full(base.shape[:2],-1,int)
        backup[~known]=-1;assert len(S)==len(base) and known[S].all()
        np.savez_compressed(out/f'{j}.npz',base=base,backup=backup,area=area,overlap=overlap,s=s,S=S,price=price,margin_milli=int(round(key['margin']*1000)),level=level);nr+=1
    print('count files',nr)
if __name__=='__main__':export(*sys.argv[1:])

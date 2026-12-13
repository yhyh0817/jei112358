"""Generate mixed-backbone packets before computing any proof; compare every raw difference to separate held-out archives."""
from pathlib import Path
from public_counts import hist
from probe_eval import file,MODELS,SEEDS,NEW,nominal,panel,SCORE
from common import dump
from summary_bounds import both
from geometry import envelope,scores_from_counts as dc
import itertools,sys,numpy as np,json,time

def build():
    bank={};meta=[];codes={};start=time.perf_counter();source=np.load('cache/pap/all.npz');ids=source['ids'];fold=source['fold'];R=source['y'].transpose(0,1,4,2,3).astype(bool);N=len(ids)//2;nom=np.repeat(nominal(N,20261212),2);X=np.zeros((2*N,6,2,320,320),bool)
    for j,name in enumerate(MODELS):
        for f in range(4):
            ix=np.flatnonzero(fold==f);mean=np.zeros((len(ix),2,320,320),np.float32)
            for seed in SEEDS:
                with file('pap',name,seed,f) as z:assert np.array_equal(z['ids'],ids[ix]);mean+=z['probs']
            X[ix,j]=(mean/3>=.5)
        print('read',name,round(time.perf_counter()-start,2))
    for t,label in enumerate(('disc','cup')):
        V=np.load(f'results/scores/probe_{label}.npz')['values'][0]
        for a,b in NEW:
            j=len(meta);q=np.stack([hist(X[i,a,t],X[i,b,t],R[i,n,t],R[i,1-n,t])for i,n in enumerate(nom)]).reshape(N,2,2,8)
            bank[str(j)]=q;codes[str(j)]=V[:,:,a]-V[:,:,b];meta.append(dict(dataset='pap',site='all',target=label,a=MODELS[a],b=MODELS[b],refs='0-1',group='probe' if a==4 else 'cross'))
    del X,R,source
    z=dict(np.load(SCORE));rows,ix=panel(z,'primary');x=np.unpackbits(np.load('cache/ima/main_predictions.npz')['pred'],axis=-1);V=np.load('results/scores/probe_ima.npz')['values'][0];Y=np.load('cache/ima/test.npz')['y'].reshape(-1,160*160)
    extra=[]
    for name in MODELS[4:]:
        mean=np.zeros((len(z['ids']),160,160),np.float32)
        for seed in SEEDS:
            with file('ima',name,seed) as f:assert np.array_equal(f['ids'],z['ids']);mean+=f['probs']
        extra.append((mean/3>=.5).reshape(len(mean),-1))
    X=np.concatenate((x,np.stack(extra,axis=1)),axis=1)
    for h,k in itertools.combinations(range(16),2):
        ok=(ix[:,h]>=0)&(ix[:,k]>=0)
        if ok.sum()<40:continue
        idx=rows[ok];refs=ix[ok][:,[h,k]];nom=nominal(len(idx),20261212);V0=V[ok][:,[h,k]]
        for a,b in NEW:
            j=len(meta);bank[str(j)]=np.stack([hist(X[i,a],X[i,b],Y[rr[n]],Y[rr[1-n]])for i,rr,n in zip(idx,refs,nom)])[:,None];codes[str(j)]=V0[:,:,a]-V0[:,:,b];meta.append(dict(dataset='ima',site='all',target='lesion',a=MODELS[a],b=MODELS[b],refs='A%02d-A%02d'%(h,k),group='probe' if a==4 else 'cross'))
    assert len(meta)==63;np.savez_compressed('cache/public_hist_transfer.npz',**bank);np.savez_compressed('cache/transfer_raw.npz',**codes);dump('cache/transfer_meta.json',meta);print('built',len(meta),time.perf_counter()-start)
    assert len(list(panels()))==63

def panels():
    bank=dict(np.load('cache/public_hist_transfer.npz'));raw=dict(np.load('cache/transfer_raw.npz'));meta=json.loads(Path('cache/transfer_meta.json').read_text())
    for j,info in enumerate(meta):
        y=bank[str(j)];n,d=y.shape[:2];nom=nominal(n,20261212);m=y.sum(2);h=y[:,:,1];A=m[:,:,1::2].sum(2);B=m[:,:,[2,3,6,7]].sum(2);AB=m[:,:,3]+m[:,:,7];P=m.sum(2);R=m[:,:,4:].sum(2);H=h.sum(2);RA=m[:,:,5]+m[:,:,7];RB=m[:,:,6]+m[:,:,7];RH=h[:,:,4:].sum(2);HA=h[:,:,1::2].sum(2);HB=h[:,:,[2,3,6,7]].sum(2)
        z=raw[str(j)];a=(dc(A,R,RA)-dc(B,R,RB)).mean(1);b=(dc(A,H,HA)-dc(B,H,HB)).mean(1);ii=np.arange(n);assert np.max(abs(z[ii,nom]-a))<1e-11 and np.max(abs(z[ii,1-nom]-b))<1e-11
        args=(A,B,AB,H,P);cond=(R,RA,RB,m[:,:,7],RH);values=np.stack([np.stack((-envelope(B,A,AB),envelope(A,B,AB))),np.stack(both(*args)),np.stack(both(*args,cond))]).mean(-1)
        I=np.full((3,2,n,2),np.nan);I[:,:,ii,nom]=values;yield info,z,I,20261212
if __name__=='__main__':build()

"""Native rasterization audit. Source table for agreement is 10.1038/s41597-022-01388-1, Table 6 (HTML /tables/7)."""
from pathlib import Path
import numpy as np,cv2,duckdb,sys,itertools,io,re,time
from common import save,dump
from score_pap import folded,PAIRS,KINDS,TARGETS
from certificate import endpoints,dual_bound
cv2.setNumThreads(1)

def contours():
    data=duckdb.sql("select path, bytes from 'data/pap_sidecar.parquet' where path like '%.txt'").fetchall();s={Path(k).stem:np.loadtxt(io.BytesIO(raw)) for k,raw in data};extras=[k for k in s if k.endswith(' 2')]
    assert len(extras)==11 and all(np.array_equal(s[k],s[k[:-2]])for k in extras)
    normal={k:v for k,v in s.items() if re.fullmatch(r'RET\d{3}O[DS]_(disc|cup)_exp[12]',k)};assert len(normal)==1952
    return normal

def raster(xy,origin):
    if origin=='centers':
        poly=xy-1-[328,7];x0,y0=np.floor(poly.min(0)).astype(int);x1,y1=np.ceil(poly.max(0)).astype(int);x=np.arange(x0,x1+1);y=np.arange(y0,y1+1)[:,None];v=np.zeros((len(y),len(x)),bool)
        for (a,b),(c,d) in zip(poly,np.roll(poly,-1,axis=0)):
            if b!=d:v^=((b>y)!=(d>y))&(x<a+(y-b)*(c-a)/(d-b))
        img=np.zeros((1920,1920),np.uint8);img[y0:y1+1,x0:x1+1]=255*v;return img
    v=np.rint(xy-origin-[328,7]).astype(np.int32);assert v.max()<1920 and v.min()>=0
    img=np.zeros((1920,1920),np.uint8);cv2.fillPoly(img,[v],255);return img

def agreement():
    z=dict(np.load('cache/pap/all.npz'));xy=contours();rows=[];start=time.perf_counter();results=[]
    for j,id in enumerate(z['ids']):
        for t,task in enumerate(TARGETS):
            masks=[raster(xy[f'{id}_{task}_exp{r+1}'],1)for r in range(2)];a,b=[m>0 for m in masks];da,db=[cv2.resize(m,(320,320),interpolation=cv2.INTER_AREA)>=128 for m in masks];assert np.array_equal(z['y'][j,:,:,:,t],np.stack([da,db]))
            f,g=[raster(xy[f'{id}_{task}_exp{r+1}'],'centers')>0 for r in range(2)]
            rows.append(dict(eye=id,target=task,centers=2*np.count_nonzero(f&g)/(np.count_nonzero(f)+np.count_nonzero(g)),native=2*np.count_nonzero(a&b)/(np.count_nonzero(a)+np.count_nonzero(b)),down=2*np.count_nonzero(da&db)/(np.count_nonzero(da)+np.count_nonzero(db))))
    for t,task in enumerate(TARGETS):
        data=[r for r in rows if r['target']==task];diag={'target':task,'published_mean':[.935,.823][t],'published_sd':[.036,.089][t]}
        for mode in ('native','down','centers'):
            a=np.array([r[mode]for r in data]);diag.update({mode+'_mean':a.mean(),mode+'_sd':a.std(ddof=1),mode+'_min':a.min()})
        results.append(diag);print(diag)
    save('pap_ref_native',rows);save('pap_ref_check',results);dump('results/tables/pap_contours.json',dict(canonical=1952,duplicate_suffix_files=11,numeric_duplicate_matches=11,downsampled_unchanged=1952,seconds=time.perf_counter()-start,status='PASS'))

def audit():
    z=dict(np.load('cache/pap/all.npz'));coords=contours();eye=np.full((3,len(z['ids']),2,2,4),np.nan);ts=time.perf_counter();rows=[];wit={};
    for f in range(4):
        ix,w=folded(z['ids'],z['fold'],f);p=w.mean(0,dtype=np.float32);del w
        for j,i in enumerate(ix):
            id=z['ids'][i]
            for t,task in enumerate(TARGETS):
                pred=[cv2.resize(y,(1920,1920),interpolation=cv2.INTER_LINEAR)>=.5 for y in p[j,:,t]];areas=[np.count_nonzero(y) for y in pred]
                for h,origin in enumerate([1,0,'centers']):
                    for r in [0,1]:
                        b=raster(coords[f'{id}_{task}_exp{r+1}'],origin)>0;ar=np.count_nonzero(b);eye[h,i,t,r]=[2*np.count_nonzero(a&b)/(ay+ar)for a,ay in zip(pred,areas)]
        print('native scoring',f,round(time.perf_counter()-ts,1));del p
    assert np.isfinite(eye).all();V=(eye[:,::2]+eye[:,1::2])/2
    for h,origin in enumerate([1,0,'centers']):
        for t,task in enumerate(TARGETS):
            for j,(a,b) in enumerate(PAIRS):
                d=V[h,:,t,:,a]-V[h,:,t,:,b];l,u,L,U=endpoints(d,[122,122]);dual_bound(d,L);dual_bound(d,U,True);l/=244;u/=244;R=d.mean(0);wit[f'low_{h}_{t}_{j}']=L;wit[f'high_{h}_{t}_{j}']=U
                rows.append(dict(origin=origin,target=task,a=KINDS[a],b=KINDS[b],r1=R[0],r2=R[1],mean=d.mean(),unanimous=int(R.min()>1e-10 or R.max()< -1e-10),low=l,high=u,reverse=int(l< -1.e-10 and u>1.e-10),both_001=int(l<-.001 and u>.001)))
            print(origin,task,'reverse',sum(r['reverse'] for r in rows[-6:]),'margin',sum(r['both_001']for r in rows[-6:]))
    save('pap_native',rows);np.savez_compressed('results/scores/pap_native.npz',eye=eye,ids=z['ids'],origins=[1,0,'centers'],targets=TARGETS,models=KINDS);np.savez_compressed('results/witnesses/pap_native.npz',**wit)
if __name__=='__main__':
 for k in sys.argv[1:]:{'agreement':agreement,'audit':audit}[k]()

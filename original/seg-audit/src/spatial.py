"""Model-independent counts, exact Dice difference intervals for arbitrary future masks."""
import cv2,numpy as np,itertools,zlib,sys,time,functools
from pathlib import Path
from common import save,dump
from geometry import envelope,scores_from_counts
from summary_bounds import both
from score_pap import folded
cv2.setNumThreads(1)
PAIRS=np.array(list(itertools.combinations(range(4),2)));a,b=PAIRS.T
BITS=(np.arange(16)[:,None]>>np.arange(4))&1
# Inventory classes A-only, B-only, both, neither for each pair and each 4-bit prediction signature.
LUT=np.stack([BITS[:,a]*(1-BITS[:,b]),BITS[:,b]*(1-BITS[:,a]),BITS[:,a]*BITS[:,b],(1-BITS[:,a])*(1-BITS[:,b])],-1).reshape(16,-1)
LABELS=('area','area_overlap','band','sector32','polar8','polar32','polar128','full8','full16','full32','center8','center16','center32')
COUNTS=np.array([1,2,8,64,64,256,1024,64,256,1024,65,257,1025]);STORAGE=('none',)+LABELS+('direct','xor')
MONO=(('area','area_overlap','band','polar8','polar32','polar128'),('area_overlap','sector32','polar32'),('area','full8','full16','full32'),('area','center8','center16','center32'))

@functools.lru_cache(maxsize=4)
def coordinates(N):
    y,x=np.indices((N,N),dtype=np.float64);full=[(y.astype(np.int32)*d//N)*d+(x.astype(np.int32)*d//N)for d in (8,16,32)];return y,x,full

def cells(R):
    N=len(R);assert R.shape==(N,N);y,x,full=coordinates(N);r=R.astype(np.uint8);i,j=np.nonzero(r)
    if len(i):
        cy,cx=i.mean(),j.mean();by=(i.min()+i.max())*.5;bx=(j.min()+j.max())*.5;span=1.5*max(np.ptp(i)+1,np.ptp(j)+1)
    else:cx=cy=bx=by=(N-1)*.5;span=float(N)
    if r.min()!=r.max():
        d=cv2.distanceTransform(r,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)+cv2.distanceTransform(1-r,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        band=np.searchsorted(np.array([1.5,3.5,7.5])*N/320,d,side='left').astype(np.int32)
    else:band=np.full_like(r,3,dtype=np.int32)
    band+=4*r;theta=np.mod(np.arctan2(y-cy,x-cx),2*np.pi);sector=np.minimum(127,(theta*(128/(2*np.pi))).astype(np.int32))
    yield np.zeros(r.shape,np.int32);yield r.astype(np.int32);yield band;yield 32*r+(sector//4)
    for m in [8,32,128]:yield band*m+sector//(128//m)
    yield from full
    u=np.floor(((y-by)/span+.5)*32).astype(np.int32);v=np.floor(((x-bx)/span+.5)*32).astype(np.int32);outside=(u<0)|(u>=32)|(v<0)|(v>=32)
    for m in (8,16,32):
        q=(u//(32//m))*m+v//(32//m);q[outside]=m*m;yield q

def lutmask(pred):
    assert pred.shape[0]==4 and pred.dtype==bool
    return sum((p.astype(np.int32)<<k) for k,p in enumerate(pred)).ravel()

def bounds_from_counts(occ,cap,areas):
    # occ[c] = |H intersect cell c|, cap[c,p,k] = cell population for pair p and class k.
    h=int(occ.sum());weights=2./np.maximum(1,areas+h);const=(areas+h==0).astype(float);bias=const[a]-const[b]
    coeff=np.stack([weights[a],-weights[b],weights[a]-weights[b],np.zeros(len(a))],1)
    assert cap.min()>=0 and np.all((occ>=0) & (occ<=cap[:,0].sum(1)))
    # The class order per pair is independent of cell. Empty or full cells give the same two bounds.
    def value(sign):
        order=np.argsort(-sign*coeff,axis=1,kind='stable');v=np.take_along_axis(coeff,order,axis=1);c=np.take_along_axis(cap,order[None],axis=2)
        allocation=np.minimum(c,np.maximum(0,occ[:,None,None]-np.cumsum(c,axis=2)+c));return bias+(allocation.sum(0)*v).sum(1)
    return np.stack([value(-1),value(1)])

def lookup(cell,C,code,h,areas):
    cell=cell.ravel();occ=np.bincount(cell[h],minlength=C);table=np.bincount(16*cell+code,minlength=16*C).reshape(C,16);cap=(table@LUT).reshape(C,6,4)
    return bounds_from_counts(occ,cap,areas),occ

def record(R,H,pred,testing=False):
    code=lutmask(pred);areas=pred.sum((1,2));h=H.ravel();sh=h.sum();r=R.ravel();cost=[];raw=[];bounds=[];vals=[]
    def enc(data):cost.append(len(zlib.compress(data,9)));raw.append(len(data))
    cost.append(0);raw.append(0);overlap=(pred[a]&pred[b]).sum((1,2));bounds.append(np.stack([-envelope(areas[b],areas[a],overlap),envelope(areas[a],areas[b],overlap)]));vals.append(None)
    for cc,C in zip(cells(R),COUNTS,strict=True):
        d,counts=lookup(cc,C,code,h,areas);bounds.append(d);vals.append(counts);assert counts.sum()==sh;enc(counts.astype('<u4').tobytes())
    enc(np.packbits(h).tobytes());enc(np.packbits(h^r).tobytes());obs=np.stack(bounds);assert obs.shape==(len(LABELS)+1,2,6)
    actual=scores_from_counts(areas,sh,(H&pred).sum((1,2)));delta=actual[a]-actual[b];assert (obs[:,0]<=delta+1e-10).all() and (obs[:,1]>=delta-1e-10).all()
    for names in MONO:
        ids=[0]+[STORAGE.index(name)for name in names];assert np.min(np.diff(obs[ids,0],axis=0))>-1e-10 and np.max(np.diff(obs[ids,1],axis=0))<1e-10
    if testing:
        Y=(pred&R).sum((1,2));tri=(pred[a]&pred[b]&R).sum((1,2));args=(areas[a],areas[b],overlap,sh,R.size)
        bare=both(*args);summary=both(*args,(r.sum(),Y[a],Y[b],tri,(r&h).sum()));assert np.allclose([bare,summary],obs[1:3],atol=1e-12,rtol=0)
    return obs,np.array(raw),np.array(cost),delta

def pap_items():
    z=dict(np.load('cache/pap/all.npz'));p=dict(np.load('results/scores/pap.npz'));ids=z['ids'];assert np.array_equal(p['eye_ids'],ids)
    for fold in range(4):
        ix,prob=folded(ids,z['fold'],fold);mask=prob.mean(0,dtype=np.float32)>=.5;del prob
        for j,i in enumerate(ix):
            for t,tag in enumerate(p['targets']):
                ref=z['y'][i,:,:,:,t].astype(bool);pred=mask[j,:,t];truth=p['eye'][0,i,t]
                yield str(tag),i,len(ids),ref,pred,truth

def ima_items():
    from ima_eval import SCORE,pair_panels
    z=dict(np.load(SCORE));y=np.load('cache/ima/test.npz')['y'].astype(bool);pr=np.load('cache/ima/main_predictions.npz')['pred'];groups=set()
    for key,d,proxy,top,ids,refs in pair_panels(z):
        label=key['refs']
        if label in groups:continue
        groups.add(label)
        for j,i in enumerate(ids):
            pred=np.unpackbits(pr[i],axis=1).reshape(4,160,160).astype(bool);yield label,j,len(ids),y[refs[j]],pred,z['values'][0,refs[j]]

def build(family):
    start=time.perf_counter();groups={};ct=0;meta=[];c0=len(STORAGE)-2;source=pap_items() if family=='pap' else ima_items()
    for tag,i,n,y,pred,true in source:
        if tag not in groups:groups[tag]=(np.full((n,2,c0,2,6),np.nan),np.zeros((n,2,len(STORAGE)),np.int32),np.zeros((n,2,len(STORAGE)),np.int32))
        arr,raw,cost=groups[tag]
        for r in range(2):
            obs,v,w,d=record(y[r],y[1-r],pred,True);assert np.max(np.abs(d-true[1-r,a]+true[1-r,b]))<1e-10
            arr[i,r]=obs;raw[i,r]=v;cost[i,r]=w;ct+=1
            if ct%100==0:print(family,tag,ct,round(time.perf_counter()-start,2))
    D=Path('results/scores');saved=dict(groups=list(groups),storage=STORAGE,counts=COUNTS)
    for tag,(arr,raw,cost) in groups.items():
        assert np.isfinite(arr).all() and (cost[:,:,1:]>0).all()
        for h,label in enumerate(STORAGE):
            c=cost[:,:,h];meta.append(dict(panel=tag,scheme=label,mask_records=c.size,raw_bytes=int(raw[:,:,h].sum()),compressed_bytes=int(c.sum()),mean_compressed=c.mean(),median_compressed=np.median(c),p95=np.quantile(c,.95),versus_xor=c.sum()/cost[:,:,-1].sum(),versus_direct=c.sum()/cost[:,:,-2].sum(),mean_width=(arr[:,:,h,1]-arr[:,:,h,0]).mean() if h<c0 else 0.))
        if family=='pap':arr=(arr[0::2]+arr[1::2])/2;raw=raw[0::2]+raw[1::2];cost=cost[0::2]+cost[1::2]
        saved[tag+'_intervals']=arr.transpose(2,3,0,4,1);saved[tag+'_bytes']=cost;saved[tag+'_raw']=raw
    np.savez_compressed(D/(family+'_spatial.npz'),**saved);save(family+'_bytes',meta);print('done',ct,round(time.perf_counter()-start,2))
if __name__=='__main__':build(sys.argv[1])

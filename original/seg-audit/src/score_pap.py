"""Reconstruct held-out scores without threshold tuning. One subject is one unit."""
import numpy as np,cv2,time,sys,itertools
from pathlib import Path
from geometry import envelope,scores_from_counts
from common import save
cv2.setNumThreads(1)
KINDS=('unet','resunet','fpn','atrous');SEEDS=(17,43,89);TARGETS=('disc','cup')
CONDS=('main','seed17','seed43','seed89','threshold40','threshold60','iou','boundary2','boundary1','boundary3')
PAIRS=list(itertools.combinations(range(4),2))

def areas(mask):return mask.sum((-1,-2),dtype=np.int64)
def edges(mask):
    x=mask.astype(np.uint8);e=x-cv2.erode(x,cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3)),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return np.flatnonzero(e),cv2.distanceTransform(1-e,cv2.DIST_L2,cv2.DIST_MASK_PRECISE).ravel()

def bf(a,b):
    i,x=a;j,y=b
    if min(len(i),len(j))==0:return np.full(3,float(len(i)==len(j)))
    tol=np.array([2,1,3])[:,None]+1e-5
    pr=(y[i]<=tol).mean(1);rc=(x[j]<=tol).mean(1)
    return 2*pr*rc/np.maximum(pr+rc,1e-15)

def folded(ids,fold,f):
    ix=np.flatnonzero(fold==f);assert len(ix)==122
    pr=np.empty((3,len(ix),4,2,320,320),np.float16)
    for j,k in itertools.product(range(3),range(4)):
        p=Path(f'results/predictions/pap_{KINDS[k]}_{SEEDS[j]}_{f}.npz')
        with np.load(p) as z:
            assert np.array_equal(z['ids'],ids[ix]);pr[j,:,k]=z['probs']
    assert pr.min()>=0 and pr.max()<=1 and np.isfinite(pr).all()
    return ix,pr

def batch(p,y):
    # p[S,N,M,T,H,W], y[N,R,T,H,W]. Returned scores [C,N,T,R,M].
    n=len(y);assert p.shape[1]==n and y.dtype==np.bool_
    pred=p.mean(0,dtype=np.float32);m=pred>=.5;vals=np.zeros((len(CONDS),n,2,2,4));ay=areas(y);am=areas(m)
    for h in range(6):
        z=(m if h==0 else (p[h-1]>=.5 if h<4 else pred>=(.4 if h==4 else .6)))
        ar=areas(z);c=areas(y[:,:,None]&z[:,None]);ab=ay[:,:,None]+ar[:,None]
        vals[h]=np.divide(2.*c,ab,out=np.ones(c.shape),where=ab>0).transpose(0,3,1,2)
        if h==0:vals[6]=np.divide(c,ab-c,out=np.ones(c.shape),where=(ab>c)).transpose(0,3,1,2)
    for i,t in itertools.product(range(n),range(2)):
        prededge=[edges(m[i,j,t]) for j in range(4)]
        for r in range(2):
            ref=edges(y[i,r,t]);vals[7:,i,t,r]=np.stack([bf(e,ref) for e in prededge],axis=1)
    inter=np.stack([areas(m[:,a]&m[:,b]) for a,b in PAIRS],axis=-1)
    overlap=scores_from_counts(ay[:,0],ay[:,1],areas(y[:,0]&y[:,1]))
    mad=np.stack([np.abs(pred[:,a]-pred[:,b]).mean((-1,-2),dtype=np.float64) for a,b in PAIRS],axis=-1)
    return vals,am.transpose(0,2,1),inter,overlap,mad,ay.transpose(0,2,1)

def smoke():
    if Path('cache/pap/all.npz').is_file():
        z=np.load('cache/pap/all.npz');mask=z['y'][:4].transpose(0,1,4,2,3).astype(bool)
    else:
        # A clean unit-only rebuild has no processed images yet.
        yy,xx=np.ogrid[:48,:48];mask=np.array([[[(yy-22-i)**2+(xx-20-3*r)**2 <= radius**2 for radius in (12,6)] for r in range(2)] for i in range(4)])
        print('standalone unit test on deterministic synthetic discs')
    p=np.tile(mask[None],(3,1,2,1,1,1)).astype(np.float16)
    v,a,c,o,d,y=batch(p,mask)
    assert np.array_equal(v[:,:,:,0,0],np.ones((len(v),4,2))) and np.allclose(v[0,:,:,1,0],o)
    assert np.array_equal(v[:,:,:,1,1],np.ones((len(v),4,2)))
    assert np.all(v[0]<=1) and np.all(v[0]>=v[6]-1e-10)
    p[:]=0;v,*_=batch(p,mask);assert np.all(v==0)
    print('identical and empty masks passed',len(CONDS))

def main():
    src=np.load('cache/pap/all.npz');ids=src['ids'];fold=src['fold'];y=src['y'].transpose(0,1,4,2,3).astype(bool);N=len(ids);assert N==488
    assert all(i[:-2]==j[:-2] and i.endswith('OD') and j.endswith('OS') for i,j in zip(ids[::2],ids[1::2]));assert np.array_equal(fold[::2],fold[1::2]);seen=np.zeros(N,int)
    eye=np.zeros((len(CONDS),N,2,2,4));a=np.zeros((N,2,4),np.int64);c=np.zeros((N,2,6),np.int64);o=np.zeros((N,2));d=np.zeros_like(c,float);ay=np.zeros((N,2,2),np.int64);t0=time.perf_counter()
    for f in range(4):
        ix,p=folded(ids,fold,f);seen[ix]+=1
        for s in range(0,len(ix),8):
            j=ix[s:s+8];eye[:,j],a[j],c[j],o[j],d[j],ay[j]=batch(p[:,s:s+8],y[j])
        del p;print('scored fold',f,len(ix),round(time.perf_counter()-t0,2))
    assert np.all(seen==1) and np.isfinite(eye).all() and eye.min()>=0 and eye.max()<=1+1e-10
    assert np.all(eye[6]<=eye[0]+1e-10);assert np.allclose(eye[6],eye[0]/(2-eye[0]),rtol=0,atol=1e-10)
    avg=lambda x:x.reshape((N//2,2)+x.shape[1:]).mean(1)
    v=(eye[:,0::2]+eye[:,1::2])/2;v=v.transpose(0,2,1,3,4);x,b=np.array(PAIRS).T;u=envelope(a[:,:,x],a[:,:,b],c);l=-envelope(a[:,:,b],a[:,:,x],c)
    for j,(ix,iy) in enumerate(PAIRS):
        dv=eye[0,:,:,:,ix]-eye[0,:,:,:,iy];assert np.all(dv<=u[:,:,j,None]+1e-10) and np.all(dv>=l[:,:,j,None]-1e-10)
    dis=1-scores_from_counts(a[:,:,x],a[:,:,b],c)
    arr=dict(values=v,eye=eye,eye_ids=ids,ids=[k[:-2] for k in ids[::2]],fold=fold[::2],models=KINDS,targets=TARGETS,conditions=CONDS,pairs=PAIRS,area=a,inter=c,ref_area=ay,ref_dice_eye=o,ref_dice=avg(o),model_dis=avg(dis),prob_dis=avg(d),upper=avg(u),lower=avg(l))
    np.savez_compressed('results/scores/pap.npz',**arr)
    rows=[]
    for t,label in enumerate(TARGETS):
        for k,model in enumerate(KINDS):
            for j,name in enumerate(CONDS):
                z=v[j,t,:,:,k];rows.append(dict(target=label,model=model,condition=name,mean=z.mean(),r1=z[:,0].mean(),r2=z[:,1].mean(),median_person=np.median(z.mean(1)),sd_person=z.mean(1).std(ddof=1),empty_main_eye=int((a[:,t,k]==0).sum()),reference_mean=o[:,t].mean(),reference_median=np.median(o[:,t])))
        print(label,'primary',v[0,t].mean((0,1)).round(6),'empty',(a[:,t]==0).sum(0),'ref',o[:,t].mean())
    save('pap_quality',rows)
if __name__=='__main__':smoke() if '--smoke' in sys.argv else main()

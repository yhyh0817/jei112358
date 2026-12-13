"""Replay box partitions. This program deliberately does not import the C optimizer or its Python binding.

Integer arithmetic with outward widening by 4e-13 per score and price and 2e-10 on the target.
All decisions in the lower-bound core are integral. The inputs remain the archived floating score table.
"""
import ctypes as ct,os,sys,itertools,time,collections
from pathlib import Path
from common import read,save,dump
from multi_riga import panels
from scipy.optimize import linear_sum_assignment
import numpy as np
F=10**13;PAD=4
Z=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS');I=ct.c_int;P=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
lib=ct.CDLL(str(Path('cache/check_int.dll' if os.name=='nt' else 'cache/check_int.so').resolve()))
lib.check_leaves.argtypes=[I,Z,P,I,ct.c_int64,I,Z,Z,Z];lib.check_leaves.restype=I

def down(x):return np.floor(x*F).astype(np.int64)-PAD
def up(x):return np.ceil(x*F).astype(np.int64)+PAD

def matrix(g,u,nom):
    v=np.empty((len(nom),8,4));a=np.arange(len(nom));v[:]=u[:,None,:]
    js=np.arange(4)[None,:];alt=np.nonzero(js!=nom[:,None])[1].reshape(-1,3)
    for s in range(8):
        for k in range(3):
            if s&(1<<k):v[a,s,alt[:,k]]=g[a,alt[:,k]]
    return v

def root(nom,g,lo,hi,target):
    # Recompute bounds independently, rounding every term down in the relaxation.
    n=len(g);j=np.argsort(nom);v=nom[j];ii,kk=linear_sum_assignment(-g[:,v]);a=v[kk];assert np.array_equal(ii,np.arange(n));paid=down(g[ii,a]);available=target-int(paid.sum());assert available>=0
    D=np.zeros((4,4),np.int64)
    for x,y in itertools.permutations(range(4),2):
        r=np.where(a==x)[0];delta=down(g[r,y])-up(g[r,x]);ks=np.arange(1,len(r)+1);D[x,y]=np.min((available-np.cumsum(np.sort(delta)[::-1])+ks-1)//ks)
    for k in range(4):D=np.minimum(D,D[:,k,None]+D[None,k,:])
    assert lo[0]==0 and hi[0]==0 and np.all(down(lo)<=-D[0]) and np.all(up(hi)>=D[:,0]),(lo,hi,D)

def check(row,g,u,nom,T,source=None):
    path=Path('results/witnesses/box')/('full_'+str(row['case'])+'_'+row['tier']+'.npz');z=dict(np.load(path)) if source is None else source;n=len(nom);fee=int(row['upper']);mask=z['mask'];assert mask.dtype==bool and mask.sum()==fee and not np.any(mask[np.arange(n),nom]);assert np.allclose(g[np.arange(n),nom],0.)
    # Explicit primal certificate of sufficiency: a rounded price and pessimistic upward rounding of every edge.
    p=np.rint(z['price']*F).astype(np.int64);worst=up(np.where(mask,g,u));value=int((np.max(worst-p,axis=1)+p[nom]).sum());U=int(np.ceil(T*F))+2000;L=int(np.floor(T*F))-2000;assert value<L
    if fee==0:return dict(splits=0,graph=0,leaves=0,corners=0,full_dp=0,slack=0,feasible_slack=(L-value)/F)
    lo=z['lo'];hi=z['hi'];assert np.all(lo<=hi);root(nom,g,lo,hi,U);tasks=[(lo,hi)];leaves=[];graph=0;splits=0
    v=matrix(g,u,nom);knots={(j,k):np.unique(v[:,:,j]-v[:,:,k]) for j,k in itertools.combinations(range(4),2)}
    for flag in z['tree']:
        l,h=tasks.pop()
        if flag in (1,2,3):
            a=l.copy();b=h.copy();a[flag]=b[flag]=.5*(l[flag]+h[flag]);tasks.extend([(a,h),(l,b)]);splits+=1
        elif flag==0:leaves.append((l,h))
        else:
            assert flag==4;connect=np.eye(4,dtype=bool);graph+=1
            for (j,k),arr in knots.items():
                if np.any((arr>=l[j]-h[k]-3e-12)&(arr<=h[j]-l[k]+3e-12)):connect[j,k]=connect[k,j]=True
            assert not (connect.astype(int)@connect@connect>0).all()
    assert not tasks and len(leaves)+graph==splits+1
    l=down(np.stack([a for a,b in leaves]));h=up(np.stack([b for a,b in leaves]));l[:,0]=h[:,0]=0
    assert np.max(np.abs(v))<9 and np.max(np.abs(l))<20*F and np.max(np.abs(h))<20*F and n<=1024
    out=np.zeros(3,np.int64);failed=lib.check_leaves(n,down(v),np.asarray(nom,np.int32),fee-1,U,len(leaves),l,h,out)
    if failed:raise AssertionError((row['case'],row['tier'],failed,out,l[failed-1],h[failed-1]))
    return dict(splits=splits,graph=graph,leaves=len(leaves),corners=out[2],full_dp=out[0],slack=out[1]/F,feasible_slack=(L-value)/F)

def main():
    data=read('box_full');assert len(data)==80;out=[];ts=time.perf_counter()
    for j,(keys,g,u,sf,nom,T) in enumerate(panels()):
        for row in data:
            if int(row['case'])!=j:continue
            target=T+len(nom)*(.01 if keys['target']=='disc' else .03);assert abs(float(row['threshold'])-target)<1e-10
            start=time.perf_counter();stats=check(row,g,u if row['tier']=='none' else sf,nom,target);out.append(dict(case=j,tier=row['tier'],cost=row['upper'],**stats,seconds=time.perf_counter()-start));save('box_replay',out)
            if len(out)%4==0:print('verified',len(out),'of',len(data),'seconds',round(time.perf_counter()-ts,1))
    assert len(out)==80;result=dict(status='PASS',cases=len(out),min_feasible_slack=min(r['feasible_slack'] for r in out),min_prune_slack=min(r['slack'] for r in out),**{k:int(sum(r[k] for r in out)) for k in ['splits','leaves','graph','corners','full_dp']},seconds=time.perf_counter()-ts);print(result);dump('results/tables/box_replay.json',result)
if __name__=='__main__':main()


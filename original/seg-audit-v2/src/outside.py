"""All numerical inputs for one check come from one anonymous public packet."""
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from public_geometry import eye,ceil,floor,D,verify
INF=1<<60

def unpack(path):
    with np.load(path,allow_pickle=False) as z:packet=dict(z)
    A,Y,area,H,s,S,m=[packet[k] for k in ('base','backup','area','overlap','s','S','margin_milli')];n,d,_=A.shape;known=Y[:,0,0]>=0
    truth=[]
    for i in range(n):
        arr=[eye(tuple(a),tuple(y),int(h),int(o)) for a,y,h,o in zip(A[i].tolist(),Y[i].tolist(),area[i],H[i])]
        truth.append(tuple(sum(v,F(0))/d if v[0] is not None else None for v in zip(*arr)))
    total=sum(x[0] for x in truth);assert total!=0;sign=1 if total>0 else -1;cut=abs(total)+F(n*int(m),1000)
    vals=[(x-hi,None if y is None else x-y,x-lo) if sign>0 else (lo-x,None if y is None else y-x,hi-x) for x,lo,hi,y in truth]
    def bounds(fn):return np.array([[fn(l),fn(g) if g is not None else 0,fn(u)] for l,g,u in vals],np.int64).T.copy()
    assert np.array_equal(known,np.array([g is not None for _,g,_ in vals])) and not (S&~known).any()
    return dict(packet=packet,visible=known,sign=sign,cut=cut,values=vals,down=bounds(floor),up=bounds(ceil),s=s.astype(np.int64),b=int(S.sum()),n=n)

def largest(z,k):
    if not k:return np.zeros(z.shape[:-1],np.int64)
    return np.partition(z,-k,axis=-1)[...,-k:].sum(-1)

def scores(y,u,s,extent=None):
    knots=np.r_[y*s,u*s]
    if extent is not None:knots=np.r_[knots,-extent,extent]
    p=np.unique(knots);Z=p[:,None]*s;A=np.maximum(u-Z,0)
    return p,A,A-np.maximum(y-Z,0)

def guard(down,up,s,Hlo,Hhi,W,b):
    """One-sided impossibility via a single forced slot, upper-bound its overlap."""
    if b<2:return b,0,0
    l,g,u=up;v=np.where(W,g,u);p,A,r=scores(v,u,s);k=b-1
    a=A-np.maximum(l-p[:,None]*s,0);bests=np.partition(r,-k,axis=1)[:,-k:];slack=A.sum(1)-Hlo-1-bests.sum(1);assert slack.min()>=0
    mandatory=(a-np.maximum(r,bests[:,:1])>slack[:,None]).any(0);assert not (mandatory&~W).any()
    m=int(mandatory.sum());l,g,u=down;v=np.where(W,g,l);p,A,r=scores(v,u,s);req=A.sum(1)-Hhi
    def sums(a):return np.column_stack((np.zeros(len(a),np.int64),np.sort(a,axis=1)[:,::-1].cumsum(1)))
    inM=sums(r[:,mandatory]);outM=sums(r[:,~mandatory]);n=len(s)
    for q in range(min(b,m),max(-1,b-n+m-1),-1):
        if np.any(inM[:,q]+outM[:,b-q]>=req):return b+m-q,m,q
    raise AssertionError('no possible primary')

def tau(y,u,s,H,k,i,extent=3*D):
    y=y.copy();y[i]=u[i];p,A,r=scores(y,u,s,extent);total=A.sum(1)
    if (total-largest(r,k)<=H).any():return INF
    if k==0:return -INF
    rest=total-A[:,i]-largest(r,k-1);ok=rest<=H
    return int((s[i]*p[ok]+H-rest[ok]).max(initial=-INF))

def interval_one(r,j,k,i):
    W=r['visible'].copy();W[[j,k]]=False;s=r['s'];b=r['b'];l,g,u=r['down'];a=tau(np.where(W,g,l),u,s,ceil(r['cut']),b-1,i)
    l,g,u=r['up'];z=tau(np.where(W,g,u),u,s,floor(r['cut']),b,i);return a,z

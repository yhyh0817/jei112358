"""Self-contained anonymous two-provider count-packet verifier. Run with python -I.
No import from the researcher or access to score matrices. Requires NumPy only.
The 8 cells have indices 1*A+2*B+4*initial. For checked rows H supplies a subcount.
"""
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
import numpy as np
import sys,json,time,itertools
D=10**12

def floor(x):return x.numerator*D//x.denominator
def ceil(x):return -floor(-x)
def dc(a,b,c):return F(2*c,a+b) if a+b else F(1)

def unbounded(a,b,c):
    if a==0:return F(int(b!=0))
    if b==0:return F(1)
    # Among masks of size t use A-only, both, neither, B-only. No t>a improves.
    # On [a-c,a], compare consecutive rational values by integer multiplication.
    # For b<=a the increments are nonpositive. Otherwise their signs switch at most once.
    lo=d=a-c;hi=a
    while lo<hi:
        t=(lo+hi)//2
        if a*(b+t)*(b+t+1)>(b+d)*(a+t)*(a+t+1):lo=t+1
        else:hi=t
    return dc(a,lo,lo)-dc(b,lo,lo-d)

def conditional(base,h,o):
    a=sum(base[1::2]);b=sum(base[j] for j in (2,3,6,7));ca=a+h;cb=b+h;A=max(1,ca);B=max(1,cb)
    weights=[(2*B if c&1 else 0)-(2*A if c&2 else 0) for c in range(8)]
    pieces=[(range(8),h)] if o<0 else [(range(4),h-o),(range(4,8),o)]
    tot=[0,0]
    for sign in range(2):
        for ids,take in pieces:
            assert 0<=take<=sum(base[j] for j in ids)
            for j in sorted(ids,key=weights.__getitem__,reverse=bool(sign)):
                h0=min(take,base[j]);tot[sign]+=h0*weights[j];take-=h0
            assert take==0
    return tuple(F(x,A*B)+int(ca==0)-int(cb==0)for x in tot)

@lru_cache(maxsize=16000)
def eye(base,backup,h,o):
    assert min(base)>=0 and sum(base)>0
    a=sum(base[1::2]);b=sum(base[i] for i in (2,3,6,7));c=base[3]+base[7];r=sum(base[4:]);nom=dc(a,r,base[5]+base[7])-dc(b,r,base[6]+base[7])
    if h<0:lo,hi=-unbounded(b,a,c),unbounded(a,b,c)
    else:lo,hi=conditional(base,h,o)
    actual=None
    if backup[0]>=0:
        assert all(0<=d<=f for d,f in zip(backup,base));t=sum(backup);assert h<0 or h==t;assert o<0 or o==sum(backup[4:]);actual=dc(a,t,sum(backup[1::2]))-dc(b,t,sum(backup[j]for j in (2,3,6,7)));assert lo<=actual<=hi
    else:assert all(d==-1 for d in backup)
    return nom,lo,hi,actual

def possible(x,u,s,H,k):
    if k<0:return False
    knots=np.unique(np.r_[x*s,u*s]);n=len(x)
    for j in range(0,len(knots),96):
        z=knots[j:j+96,None]*s;A=np.maximum(u-z,0);base=A.sum(1)
        if k:
            savings=A-np.maximum(x-z,0);base-=np.partition(savings,n-k,axis=1)[:,-k:].sum(1)
        if (base<=H).any():return True
    return False

def verify(path):
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)=={'base','backup','area','overlap','s','S','price','margin_milli','level'}
        A,Y,area,H,s,S,p,m,t=[z[k] for k in ('base','backup','area','overlap','s','S','price','margin_milli','level')]
    n,d,c=A.shape;assert A.shape==Y.shape and c==8 and d in (1,2) and n<=10000 and S.shape==s.shape==(n,)
    assert S.dtype==bool and all(x.dtype.kind in 'iu' for x in (A,Y,area,H,s,m,t));assert np.isin(s,[1,-1]).all() and area.shape==H.shape==(n,d)
    assert t in (0,1,2) and m in (0,1,20) and abs(p)<=2.01;assert (area>=0).all() if t>=1 else (area==-1).all();assert (H>=0).all() if t==2 else (H==-1).all()
    known=Y[:,0,0]>=0;assert known[S].all() and (Y[~known]==-1).all() and (Y[known]>=0).all()
    terms=[]
    for i in range(n):
        arr=[eye(tuple(a),tuple(y),int(h),int(o)) for a,y,h,o in zip(A[i].tolist(),Y[i].tolist(),area[i],H[i])]
        terms.append([sum(v,F(0))/d if v[0] is not None else None for v in zip(*arr)])
    total=sum(q[0] for q in terms);assert total!=0;cut=abs(total)+F(n*int(m),1000);sign=1 if total>0 else -1
    def gain(x,a,b):return x-a if sign==1 else b-x
    u=[gain(x,lo,hi)for x,lo,hi,y in terms];observed=[gain(x,y,y) if y is not None else gain(x,hi,lo) for x,lo,hi,y in terms]
    # Sufficiency using just the primary subset. Every other gain is allowed its worst endpoint.
    price=floor(F(float(p)));upper=np.array([ceil(v) for v in u],np.int64);primary=np.array([ceil(a) if use else b for a,b,use in zip(observed,upper,S)],np.int64)
    bound=int(np.maximum(0,primary-price*s).sum());assert bound<=floor(cut),(path,bound,floor(cut))
    # Necessity using all checked slots. Give all remaining slots their most favorable endpoint.
    x=np.array([floor(v)for v in observed],np.int64);ux=np.array([floor(v)for v in u],np.int64);k=int(S.sum());assert not possible(x,ux,s,ceil(cut),k-1),(path,k)
    return dict(task=int(path.stem),n=n,primary=k,extra=int(known.sum())-k,slack_units=floor(cut)-bound,level=int(t),margin=int(m))

def test():
    n=7;alls=range(1<<n);pop=int.bit_count;cases=0
    for a in alls:
        for b in alls:
            best=max(dc(pop(a),pop(k),pop(a&k))-dc(pop(b),pop(k),pop(b&k))for k in alls);assert best==unbounded(pop(a),pop(b),pop(a&b));cases+=1
    rng=np.random.default_rng(144123);checks=0
    for _ in range(120):
        a,b,r=map(int,rng.integers(0,1<<n,3));base=tuple(map(int,np.bincount([((a>>j)&1)+2*((b>>j)&1)+4*((r>>j)&1)for j in range(n)],minlength=8)))
        grouped={}
        for k in alls:
            for key in ((pop(k),-1),(pop(k),pop(k&r))):grouped.setdefault(key,[]).append(dc(pop(a),pop(k),pop(a&k))-dc(pop(b),pop(k),pop(b&k)))
        for (h,o),x in grouped.items():assert (min(x),max(x))==conditional(base,h,o);checks+=1
    print(dict(status='PASS',unrestricted=cases,conditional=checks))
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:
        t=time.perf_counter();results=[verify(p)for p in sorted(Path(sys.argv[1]).glob('*.npz'))];assert results
        rec=dict(checked=len(results),scale=D,seconds=time.perf_counter()-t,min_slack=min(x['slack_units']for x in results));print(rec);rec['costs']=results;Path(sys.argv[2]).write_text(json.dumps(rec,indent=2))

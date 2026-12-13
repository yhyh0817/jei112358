"""Exhaustive reference, intentionally no price, dual or ranking primitive in truth()."""
from kernels4 import *
from functools import lru_cache
@lru_cache(256)
def masks(n):
    z=np.arange(1<<n)[:,None];return ((z>>np.arange(n))&1).astype(np.int64)
class Truth:
    def __init__(self,u,s):
        m=masks(len(s));self.u=u;self.ex=m[(m@s)==0].T.copy();self.sub=[m[m.sum(1)==k] for k in range(len(s)+1)]
    def cost(self,y,k):
        # Given each subset, unrevealed rows can attain u independently.
        known=self.sub[k].astype(bool);vectors=np.where(known,y,self.u)
        return int((vectors@self.ex).max(1).min())
    def truth(self,y,k,i,values):
        # All verification subsets x all quota-preserving switches x all proposed slot values.
        # Enumerating exactly k is sufficient by monotonicity as y<=u, including tied entries.
        known=self.sub[k].astype(bool);m=len(values);data=np.tile(np.where(known,y,self.u),(m,1,1))
        data[:,known[:,i],i]=values[:,None]
        return (data@self.ex).max(axis=2).min(axis=1)

def dice(a,x):
    den=a.bit_count()+x.bit_count();return F(2*(a&x).bit_count(),den) if den else F(1)
def pixcase(rng,n,tier):
    pixels=4;allm=range(1<<pixels);tuples=[];nom=[];sets=[];truth=[];seen=0
    for _ in range(n):
        a,b,r,z=map(int,rng.integers(0,1<<pixels,4)); tuples.append((a,b,r,z))
        ids=[x for x in allm if (tier<1 or x.bit_count()==z.bit_count()) and (tier<2 or (x&r).bit_count()==(z&r).bit_count())];seen+=len(ids)
        ctr=lambda x:dice(a,x)-dice(b,x)
        nom.append(ctr(r));sets.append([ctr(x) for x in ids]);truth.append(ctr(z))
    total=sum(nom)
    if not total:return None
    sign=1 if total>0 else -1;factor=21000
    def convert(x):
        q=x*factor;assert q.denominator==1;return int(q)
    allowed=[np.array(sorted({convert(sign*(v-y)) for y in ys}),np.int64) for v,ys in zip(nom,sets)]
    actual=np.array([convert(sign*(v-y)) for v,y in zip(nom,truth)],np.int64)
    low=np.array([z.min() for z in allowed]);high=np.array([z.max() for z in allowed]);tri=np.array([low,actual,high])
    H=convert(abs(total)+F(n*int(rng.choice([0,1,20])),1000));return tri,H,allowed,seen,tuples

def make(rng,j,pixel):
    n=int(rng.integers(4,8 if pixel else 10));m=int(rng.integers(3,n));W=np.zeros(n,bool);W[rng.permutation(n)[:m]]=True
    s=rng.permutation(np.where(np.arange(n)<int(rng.integers(1,n)),1,-1)).astype(np.int64);k=int(rng.integers(2,m))
    if pixel:
        q=pixcase(rng,n,j%3)
        while q is None:q=pixcase(rng,n,j%3)
        tri,H,allowed,seen,meta=q;l,g,u=tri
    else:
        l=rng.integers(-5,5,n);u=l+rng.integers(0,8,n);g=rng.integers(l,u+1);tri=np.array([l,g,u]);allowed=[np.arange(a,z+1) for a,z in zip(l,u)]
        H=int(rng.integers(0,2*n+1));seen=0;meta=None
    ref=Truth(u,s);low=np.where(W,g,l);high=np.where(W,g,u)
    # Try every admissible budget; separate certified packets from stress inputs.
    valid=[]
    for b in range(2,m):
        lb=ref.cost(high,b);ub=ref.cost(low,b-1)-1
        if not pixel and j%2==0 and lb<=ub:valid.append((b,int(rng.integers(lb,ub+1))))
        elif lb<=H<=ub:valid.append((b,H))
    if valid:k,H=valid[int(rng.integers(len(valid)))]
    assert bool(valid)==(ref.cost(high,k)<=H<ref.cost(low,k-1))
    return ref,W,s,tri,k,H,allowed,seen,meta,int(bool(valid))

def test_one(rng,j,pixel):
    ref,W,s,tri,b,H,allowed,seen,meta,valid=make(rng,j,pixel);l,g,u=tri;P0=pairs_for(W);ids=np.flatnonzero(~W);out=[]
    for lower,k in [(True,b-1),(False,b)]:
        obj=Sweep(tri,s,H,W,k,lower);batch=obj.query(P0);one=cached(obj,P0);plain=direct((W,s,H,k,lower),P0,tri)
        assert np.array_equal(batch,one) and np.array_equal(batch,plain),(j,lower,batch,one,plain);out.append(batch)
    row=Counter(tables=1,certified=valid,triples=len(P0)*len(ids),mask_rows=seen,slot_values=0,kept=0,interior=0,grid_only=0,singleton=0,empty=0,quota_masks=ref.ex.shape[1],subset_switch_value_checks=0)
    for h,(r,t) in enumerate(P0):
        M=W.copy();M[[r,t]]=False;lo=np.where(M,g,l);hi=np.where(M,g,u)
        for q,i in enumerate(ids):
            values=allowed[i];L=out[0][h,q];U=out[1][h,q]
            a=ref.truth(lo,b-1,i,values)>H;z=ref.truth(hi,b,i,values)<=H
            assert np.array_equal(a,values>=L) and np.array_equal(z,values<=U),(j,pixel,l,g,u,s,H,b,r,t,i,values,a,z,L,U)
            ok=a&z;row['slot_values']+=len(values);row['subset_switch_value_checks']+=len(values)*(len(ref.sub[b-1])+len(ref.sub[b]))*ref.ex.shape[1]
            row['kept']+=int(ok.any());row['interior']+=int(ok.any() and not(ok[0] or ok[-1]));row['grid_only']+=int(L<=U and not ok.any());row['singleton']+=int(L==U);row['empty']+=int(L>U)
            if not pixel:assert (L==values[a].min() if a.any() else L==INF) and (U==values[z].max() if z.any() else U==-INF)
    return dict(case=j,kind='pixel' if pixel else 'integer',tier=j%3 if pixel else -1,n=len(W),m=int(W.sum()),b=b,H=H,**row,output=sha_out(*out))

def run(stage):
    verify_core();pilot=stage=='pilot';assert pilot or stage=='full'
    if not pilot:confirm()
    lock('truth_code',[Path(__file__).resolve()]);start=clock();out=[];summ=[]
    for px,N in [(False,48 if pilot else 720),(True,24 if pilot else 720)]:
        rng=np.random.default_rng(seed(stage+str(px)));q=[]
        for j in range(N):
            if j%25==0:check(60)
            row=test_one(rng,j,px);out.append(row);q.append(row)
        for mode in ['all','certified','stress']:
            r=[z for z in q if mode=='all' or z['certified']==int(mode=='certified')]
            a={k:sum(x[k] for x in r) for k in ('tables','triples','slot_values','mask_rows','kept','interior','grid_only','singleton','empty','subset_switch_value_checks')}
            summ.append(dict(kind=q[0]['kind'],group=mode,**a));print(summ[-1])
    writecsv(O/f'{stage}_exhaustive.csv',out);save(O/f'{stage}_exhaustive.json',dict(at=now(),passed=True,seconds=clock()-start,summary=summ))
if __name__=='__main__':run(sys.argv[1])

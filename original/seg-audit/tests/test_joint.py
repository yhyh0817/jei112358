"""D8 reductions, simultaneous solver and zero-error online lower bound."""
import numpy as np,itertools,time
from common import dump
from joint_audit import joint
from geometry import envelope
from summary_bounds import both
from certificate import exchange
from positive import signs

def masks(*sets):
    y=np.zeros((len(sets),1004),bool)
    for i,S in enumerate(sets):y[i,list(S)]=True
    return y

def dice(a,b):return 2*np.count_nonzero(a&b)/(a.sum()+b.sum())

def graphs():
    C=set(range(998));P={998,999};Q={1000,1001};A,B,H=masks(C|P,C|Q,(C-{4,5})|P|{1002,1003});R=A
    assert min(dice(x,y) for x,y in itertools.combinations([A,B,H],2))>=.996
    x=dice(A,R)-dice(B,R);h=dice(A,H)-dice(B,H);assert np.isclose(x,.002) and np.isclose(x,h)
    p=envelope(1000,1000,998);b=both(1000,1000,998,1000,len(A),(1000,1000,998,998,998));assert abs(p-4/1002)<1e-12 and np.allclose(b,[-.002,.002]);count=choices=0
    for m in range(2,6):
        edges=list(itertools.combinations(range(m),2));u=np.array(edges);queries=((np.arange(2**(m+1))[:,None]>>np.arange(m+1))&1).astype(bool);nm=queries.sum(1);vqs=queries[:,u].sum(-1)
        costs=[(x+t)*(3-vqs-queries[:,[-1]])+(x-h)*(vqs+queries[:,[-1]]) for t in (p,-b[0])]
        for mask in range(1,2**len(edges)):
            keep=((mask>>np.arange(len(edges)))&1).astype(bool)
            if len(np.unique(u[keep]))!=m:continue
            cov=np.all(vqs[:,keep]>=1,axis=1);tau=int(nm[cov].min());need=(queries[:,[-1]]+vqs[:,keep]>=2).all(1)
            for cost in costs:
                good=cost[:,keep].max(1)<3*x;assert np.array_equal(good,need) and nm[good].min()==tau+1;choices+=len(good)
            count+=1
    return count,choices

def online_check():
    C=set(range(998));P={998,999};Q={1000,1001};A,B,R,H,F=masks(C|P,C|Q,C|{998,1000},C|{998,1001},C|{998,1003})
    d=lambda y:dice(A,y)-dice(B,y)
    assert abs(d(R))<1e-12 and abs(d(H))<1e-12 and abs(d(F)-.001)<1e-12 and abs(d(B)+.002)<1e-12
    assert (R&H).sum()==(R&B).sum()==999 and H.sum()==B.sum()==1000
    lower,upper=both(1000,1000,998,1000,len(A),(1000,999,999,998,999));assert lower<=d(B)+1e-12 and d(H)<=upper+1e-12
    count=0
    for m in range(1,8):
        pos=np.arange(m);s=np.r_[np.ones(m),-np.ones(m+1)].astype(int);g=np.zeros(len(s));l=np.r_[np.full(m,-upper),np.zeros(m+1)];u=np.r_[np.full(m,-lower),np.zeros(m+1)]
        for i in pos:
            Y=g.copy();Y[i]=-d(B);assert exchange(g,s)<d(F)<exchange(Y,s)
            known=pos!=i;lo=np.zeros(len(g));lo[:m][~known]=u[:m][~known];assert exchange(lo,s)>d(F)
            assert len(signs(Y,l,s,[d(F)])[0][0])==1
        for ordering in itertools.permutations(pos):
            ranks=[ordering.index(i)+1 for i in pos];assert max(ranks)==m and sum(ranks)==m*(m+1)//2;count+=1
    return count

def compare():
    rng=np.random.default_rng(711209);trials=checked=0
    for n in range(4,11):
        patterns=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(bool)
        for _ in range(12):
            s=rng.permutation(1-2*(np.arange(n)%2));k=int(rng.integers(2,5));g=rng.normal(size=(k,n));u=g+rng.uniform(0,2,(k,n));legal=patterns[patterns@s==0].astype(float);T=(g@legal.T).max(1)+rng.uniform(.1,1.5,k)
            losses=np.where(patterns[:,None,:],g[None],u[None])@legal.T;ok=(losses.max(2)<=T).all(1);v=patterns[ok].sum(1).min();stats,mask,sub=joint(g,u,s,T);assert stats['exact'] and mask.sum()==v and np.all((np.where(mask,g,u)@legal.T).max(1)<=T+1e-10);trials+=1;checked+=len(patterns)*len(legal)*k
    return trials,checked
if __name__=='__main__':
    start=time.perf_counter();t,c=graphs();o=online_check();v,j=compare();z=dict(status='PASS',graphs=t,disclosures=c,search_orders=o,solver_panels=v,panel_action_products=j,seconds=time.perf_counter()-start);print(z);dump('results/tables/joint_tests.json',z)

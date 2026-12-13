"""Portable verifier. Inputs are the public package only. Uses no research imports.
Two signs are scaled integers, gains are outward-enclosed, prices need not be trusted.
The token S is a primary release, D a superset if later extra information is supplied.
"""
from pathlib import Path
import sys, time, json
import numpy as np
D=10**12

def rounded(x,upper):
    # Use exact IEEE integer ratios for floor/ceiling; no floating product rounding.
    def one(a):
        n,d=float(a).as_integer_ratio();return -((-n*D)//d) if upper else (n*D)//d
    return np.array([one(z) for z in np.ravel(x)],np.int64).reshape(np.shape(x))

def frontier_feasible(x,u,s,H,k):
    if k<0:return False
    # Verify one budget independently by two-sided order statistic, chunk to bound memory.
    prices=np.unique(np.concatenate((x*s,u*s)))
    for i in range(0,len(prices),96):
        v=prices[i:i+96,None]*s;initial=np.maximum(0,u-v);keep=initial.sum(1)
        if k:
            negative=np.maximum(0,x-v)-initial
            keep+=np.partition(negative,k-1,axis=1)[:,:k].sum(1)
        if np.any(keep<=H):return True
    return False

def verify(path):
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)=={'s','l','u','H','S','released','price','lower_cost'}
        s,u,l,H,S,y,p,b=[z[k] for k in ('s','u','l','H','S','released','price','lower_cost')]
    n=len(s);assert n<=100000 and S.dtype==bool and all(q.shape==(n,) for q in (s,l,u,y,S))
    assert np.all(np.isin(s,[-1,1])) and (l<=u).all() and (l>=-2.001).all() and (u<=2.001).all() and abs(p)<=2.01 and abs(H)<=3*n
    known=np.isfinite(y);assert np.all(known[S]) and np.isnan(y[~known]).all() and np.all((l[known]<=y[known])&(y[known]<=u[known]))
    b=int(b);k=int(S.sum());assert 0<=b<=k<=n;s=s.astype(np.int64)
    # Proof that the selected set of size k works with no supplemental information.
    P=rounded(p,False);bound=int(np.maximum(rounded(np.where(S,y,u),True)-s*P,0).sum());assert bound<=rounded(H,False)
    # Check both endpoint optima with opposing directed rounding. On ties, fail closed.
    for hidden,cost in [(l,b),(u,k)]:
        x=np.where(known,y,hidden)
        assert not frontier_feasible(rounded(x,False),rounded(u,False),s,rounded(H,True),cost-1)
        assert frontier_feasible(rounded(x,True),rounded(u,True),s,rounded(H,False),cost)
    return b,k
if __name__=='__main__':
    t=time.perf_counter();paths=sorted(Path(sys.argv[1]).glob('*.npz'));assert paths
    out=[(p.stem,*verify(p)) for p in paths];result={'checked':len(out),'endpoints_agree':sum(a==b for _,a,b in out),'scale':D,'duration':time.perf_counter()-t,'costs':out};print({k:v for k,v in result.items() if k!='costs'})
    if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(result,indent=2))

from rank_swap import *
import json,itertools

def test():
    rng=np.random.default_rng(91530);trials=0;pruned=valid=0
    for rep in range(300):
        n=4+rep%14;s=rng.permutation(np.where(np.arange(n)%2,1,-1));l=rng.integers(-8,3,n);u=l+rng.integers(0,12,n);g=rng.integers(l,u+1);W=rng.permutation(np.arange(n)<(2+rep%(n-2)))
        k=1+rep%(n-1);I=np.flatnonzero(~W);J=np.flatnonzero(W);T=np.array([(j,h,i) for j,h in itertools.combinations(J,2) for i in I]);assert len(T)>0
        for lower in (True,False):
            repl=l if lower else u;y=np.where(W,g,repl);p,A,r=scores(y,u,s,3*D);H=int((A.sum(1)-largest(r,k)).min())+(-int(rng.integers(1,6)) if lower else int(rng.integers(-3,6)))
            block=Rank(y,u,s,H,k,repl);ans=block.thresholds(T)
            if lower:free,ok=block.candidates(W);assert np.array_equal(free,I)
            for j0,(j,h,i) in enumerate(T):
                z=y.copy();z[[j,h]]=repl[[j,h]];v=tau(z,u,s,H,k,i);assert v==ans[j0],(n,j0,v,ans[j0]);trials+=1
                if lower:
                    f=np.searchsorted(I,i)
                    if not(ok[j,f] and ok[h,f]):assert v>=u[i];pruned+=1
                    else:valid+=1
    result=dict(cases=300,thresholds=trials,filtered=pruned,kept=valid,passed=True);print(result);(Path(os.environ['V2'])/'results/rank_unit.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':test()

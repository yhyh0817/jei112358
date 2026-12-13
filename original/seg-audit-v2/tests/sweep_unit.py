from sweep import *
from rank_swap import Rank

def unit():
    rng=np.random.default_rng(673211);count=direct=0
    for case in range(405):
        n=3+case%19;sc=int(rng.choice([1,3,10000000000]));s=rng.permutation(np.where(np.arange(n)%2,1,-1));l=rng.integers(-11,9,n)*sc;u=l+rng.integers(0,12,n)*sc;g=rng.integers(l,u+1);W=rng.permutation(np.arange(n)<2+case%(n-2));k=1+case%(n-1)
        pairs=pairs_for(W);I=np.flatnonzero(~W);tr=expand(pairs,I);tri=np.array([l,g,u]);H=int(rng.integers(-1,4*n)*sc)
        for side in [True,False]:
            y=np.where(W,g,l if side else u);block=Rank(y,u,s,H,k,l if side else u);expected=matched_ref(block,tr,tri,side);alg=Sweep(tri,s,H,W,k,side);out=alg.query(pairs).ravel();count+=len(out)
            if not np.array_equal(expected,out):
                ix=int(np.flatnonzero(expected!=out)[0]);raise AssertionError((case,n,k,side,tr[ix],expected[ix],out[ix],W,l,g,u,s,H))
            for j in rng.choice(len(tr),size=min(6,len(tr)),replace=False):
                a,b,i=tr[j];z=y.copy();z[[a,b]]=(l if side else u)[[a,b]];cut=tau(z,u,s,H,k,i)
                for x in [l[i],g[i],u[i]]:
                    if side:assert (x>cut)==(x>=out[j])
                    else:assert (x<=cut)==(x<=out[j])
                    direct+=1
    stats=dict(passed=True,tables=405,thresholds=count,direct=direct);print(stats);(OUT/'sweep_unit.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':unit()

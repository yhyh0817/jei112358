"""Exhaustion, primal/dual agreement, exact query and trimming frontiers. No real data."""
import numpy as np,itertools,json,time,sys
from geometry import envelope,scores_from_counts
from certificate import *
rng=np.random.default_rng(861211);stats={};timer=time.time()
def rec(k,x=1):stats[k]=stats.get(k,0)+int(x)
def close(a,b):assert np.allclose(a,b,atol=1e-8,rtol=0),(a,b)

def geometry():
    for n in range(1,9):
        m=2**n;cnt=np.array([i.bit_count() for i in range(m)]);q=np.arange(m);ov=cnt[q[:,None]&q];d=scores_from_counts(cnt[:,None],cnt[None],ov)
        bound=envelope(cnt[:,None],cnt[None],ov)
        for j in q:close((d[j][None,:]-d).max(1),bound[j])
        rec('mask_triples',m**3)
    for _ in range(500):
        a,b=rng.integers(0,15000,2);c=rng.integers(min(a,b)+1);d=a-c;t=np.arange(a+1);true=np.max(scores_from_counts(a,t,t)-scores_from_counts(b,t,np.maximum(0,t-d)));close(true,envelope(a,b,c));rec('cardinality_tests',a+1)
    print('geometry',stats)

def check_binary():
    for n in range(2,11):
        mask=(np.arange(1<<n)[:,None]>>np.arange(n))%2==1;counts=mask.sum(1)
        for rep in range(60):
            s=rng.choice([-1,1],n);s[:2]=[1,-1];g=rng.normal(size=n);u=g+rng.random(n)*3
            if rep%4==0:g=g.round(1);u=np.maximum(g,u.round(1))
            ok=mask@s==0;perm=mask[ok];gain=perm@g;mx=gain.max();close(mx,exchange(g,s));close(mx,loss_fast(g,s));rec('feasible_exchanges',len(gain))
            # Independent brute force over all revealed subsets AND every assignment
            raw=np.where(mask,g,u);v=(raw@perm.T).max(1);b,t,order=proof_frontier(g,u,s);ref=np.full(n+1,np.inf);np.minimum.at(ref,counts,v);close(ref,b);rec('subset_assignment_products',len(v)*len(gain));rec('proof_instances')
            for k in range(n+1):
                z=u.copy();z[order[k,:k]]=g[order[k,:k]];close(exchange(z,s),b[k]);close(np.maximum(z-s*t[k],0).sum(),b[k]);rec('budget_certificates')
            target=rng.random()*max(1,mx);f=min_flip(g,s,target);can=gain>target
            if can.any():assert len(f)==perm[can].sum(1).min() and g[f].sum()>target and s[f].sum()==0
            else:assert f is None
            if n%2==0:
                for i,(value,drop) in enumerate(trim(g)):
                    k=2*i;z=mask[counts==k];sub=g[np.where(~z)[1]].reshape(len(z),n-k);truth=spread(sub).min() if k<n else 0;close(value,truth);rec('trim_subsets',len(z))
    print('binary',stats)

def check_sparse():
    for n in (3,4,5,6):
        for r in (2,3,4):
            all_a=np.array(list(itertools.product(range(r),repeat=n)))
            for rep in range(24):
                nom=rng.integers(r,size=n);q=np.bincount(nom,minlength=r);idx=np.arange(n);ok=rng.random((n,r))<(.55 if rep%2 else 1);ok[idx,nom]=True;v=rng.normal(size=(n,r));v[~ok]=np.nan
                cand=all_a[(np.stack([(all_a==j).sum(1) for j in range(r)],1)==q).all(1)&ok[idx,all_a].all(1)]
                truth=v[idx,cand].sum(1);x,y,a,b=endpoints(v,q);close([x,y],[truth.min(),truth.max()]);dual_bound(v,a);dual_bound(v,b,True);rec('assignment_instances');rec('feasible_assignments',len(truth))
                additive=rng.normal(size=n)[:,None]+rng.normal(size=r);additive[~ok]=np.nan;lo,hi,*_=endpoints(additive,q);close(lo,hi);rec('additive_controls')
                if rep>=8:continue
                g=v[idx,nom,None]-v;u=g+rng.random(g.shape);u[idx,nom]=0
                choices=np.argwhere(ok&(np.arange(r)[None]!=nom[:,None]));L=len(choices)
                if L>12 or not L:continue
                maxreal=g[idx,cand].sum(1).max();maxopt=u[idx,cand].sum(1).max();threshold=(maxreal+maxopt)*.5+1e-6
                trial,res=proof_multi(g,u,nom,threshold);assert res.success,res.message
                best=np.inf
                for k in range(L+1):
                    for ss in itertools.combinations(range(L),k):
                        vals=u.copy();i,j=choices[list(ss)].T;vals[i,j]=g[i,j];rec('multi_proof_subsets')
                        if vals[idx,cand].sum(1).max()<=threshold:best=k;break
                    if best!=np.inf:break
                assert best==round(res.fun),(best,res);rec('multi_proof_instances')
                if maxreal>1e-6:
                    dest,res=flip_multi(g,nom,maxreal*.5);assert res.success;want=(cand[g[idx,cand].sum(1)>maxreal*.5]!=nom).sum(1).min();assert want==round(res.fun);rec('multi_flip_instances')
    for n in (4,6,8,10):
        for j in range(8):
            h=rng.normal(size=(n,3));b=int(rng.choice(np.arange(0,n,2)));rows=np.array(list(itertools.combinations(range(n),n-b)));vals=spread(h[rows],axis=1).max(1);val,ret,low,rg,status=joint_retention(h,b);assert not status;close(val,vals.min());rec('joint_design_instances');rec('joint_design_subsets',len(vals))
    print('sparse',stats)
if __name__=='__main__':
    geometry();check_binary();check_sparse();stats.update(elapsed=time.time()-timer,verdict='PASS');open('results/tables/unit_tests.json','w').write(json.dumps(stats,indent=2));print('PASS',stats)

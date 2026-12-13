"""Simultaneous exclusion of all challengers, or one explicit shared-reference challenge."""
import sys,itertools,time,collections
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy import sparse
from certificate import exchange,loss_fast,proof_min,min_flip,TOL
from online import nominal,pap_panels,TIERS
from common import save,dump


def loss(g,u,s,paid):return np.array([loss_fast(d,s) for d in np.where(paid[None],g,u)])

def joint(g,u,s,targets,limit=12):
    """One budget variable per item, one independent price per competitor."""
    k,n=g.shape;assert np.all(g<=u+1e-9) and np.all(loss(g,u,s,np.ones(n,bool))<=targets+1.e-10)
    single=np.zeros((k,n),bool)
    for l in range(k):single[l,proof_min(g[l],u[l],s,targets[l])[0]]=True
    union=single.any(0);lb=int(single.sum(1).max());mask=union.copy();changed=np.arange(n);forced=np.zeros(n,bool)
    for i in range(n):
        seen=changed!=i;forced[i]=np.any(loss(g,u,s,seen)>targets+1.e-9)
    assert not np.any(forced&~union);lb=max(lb,int(forced.sum()))
    for i in np.argsort(np.sum(u-g,0),kind='stable'):
        if not mask[i] or forced[i] or mask.sum()<=lb:continue
        mask[i]=False
        if np.any(loss(g,u,s,mask)>targets):mask[i]=True
    ub=int(mask.sum());before=ub;status='bounds';assert lb<=ub
    if lb<ub:
        # slack_j_i >= u_j_i - (u_j_i-g_j_i)*x_i - s_i*t_j. Knot prices suffice.
        rows=np.arange(k*n);cols=n+k+rows;nc=n+k+k*n;li=np.tile(np.arange(n),k);cj=np.repeat(np.arange(k),n)
        m=sparse.coo_matrix((np.r_[(u-g).ravel(),s[li],np.ones(k*n)],(np.tile(rows,3),np.r_[li,n+cj,cols])),shape=(k*n,nc)).tocsc()
        sums=sparse.coo_matrix((np.ones(k*n),(cj,cols)),shape=(k,nc));A=sparse.vstack([m,sums,sparse.csr_matrix(np.r_[np.ones(n),np.zeros(k+k*n)][None])],format='csc');mult=1000.
        lower=np.r_[forced.astype(float),np.minimum(s*g,s*u).min(1),np.zeros(k*n)];upper=np.r_[np.ones(n),np.maximum(s*g,s*u).max(1),np.full(k*n,np.inf)]
        c=np.r_[np.ones(n),np.zeros(k+k*n)];result=milp(c,integrality=c,bounds=Bounds(lower,upper),constraints=LinearConstraint(A*mult,np.r_[u.ravel(),np.full(k,-np.inf),lb]*mult,np.r_[np.full(k*n,np.inf),targets,ub]*mult),options={'time_limit':limit,'mip_rel_gap':1.e-8});status=str(result.status)
        if result.mip_dual_bound is not None and np.isfinite(result.mip_dual_bound):lb=max(lb,int(np.ceil(result.mip_dual_bound-1e-6)))
        if result.x is not None:
            sel=result.x[:n]>.5
            if sel.sum()<ub and np.all(loss(g,u,s,sel)<=targets+1e-10):mask=sel;ub=int(sel.sum())
        assert lb<=ub,(lb,ub,result.message)
    assert np.all(loss(g,u,s,mask)<=targets+1e-10)
    return dict(kind='exclude',largest_single=int(single.sum(1).max()),union=int(union.sum()),forced=int(forced.sum()),greedy=before,lower=lb,upper=ub,status=status,exact=int(lb==ub)),mask,single

def data(family):
    if family=='pap':
        z=dict(np.load('results/scores/pap.npz'));src=list(pap_panels());names=z['models'].tolist()
        for t,label in enumerate(z['targets']):yield str(label),z['values'][0,t],np.stack([r[3]for r in src[6*t:6*t+6]]),names
    else:
        from ima_eval import SCORE,pair_panels
        z=dict(np.load(SCORE));names=z['models'].tolist()
        for key,section in itertools.groupby(pair_panels(z),key=lambda z:z[0]['refs']):
            sets=list(section);assert len(sets)==6;refs=sets[0][-1];yield key,z['values'][0,refs],np.stack([r[3]for r in sets]),names

def main(family):
    start=time.perf_counter();out=[];obs={};pairs=list(itertools.combinations(range(4),2))
    for group,X,inter,names in data(family):
        n=len(X);ii=np.arange(n)
        for seed in [45001,45002]:
            a=nominal(n,seed);s=1-2*a;means=X[ii,a].mean(0);win=int(means.argmax());rivals=[j for j in range(4) if j!=win];d=np.stack([X[:,:,win]-X[:,:,j]for j in rivals]);x=d[:,ii,a];g=x-d[:,ii,1-a];T=x.sum(1);assert np.min(T)>TOL*n
            for tier in ('none','area_overlap'):
                lo=[]
                for j in rivals:
                    num=pairs.index(tuple(sorted((win,j))));sg=1 if win<j else -1;lo.append(sg*inter[num,TIERS.index(tier),int(sg<0),ii,a])
                u=x-np.stack(lo);assert (g<=u+1e-10).all()
                for margin in [0.,.001,.02]:
                    ts=time.perf_counter();key=len(out);target=T+n*(margin+TOL);best=[]
                    for l in range(3):
                        ix=min_flip(g[l],s,target[l]);
                        if ix is not None:best.append((len(ix),l,ix))
                    if best:
                        k,j,ix=min(best,key=lambda r:(r[0],r[1]));paid=np.zeros(n,bool);paid[ix]=True;assert not s[paid].sum() and g[j,paid].sum()>target[j];result=dict(kind='explicit',challenger=names[rivals[j]],lower=k,upper=k,status='exact_exchange',exact=1)
                    else:
                        result,paid,single=joint(g,u,s,target);obs[f'{key}_individual']=single
                    obs[f'{key}_paid']=paid;obs[f'{key}_nom']=a
                    out.append(dict(case=key,dataset=family,panel=group,n=n,seed=seed,leader=names[win],tier=tier,margin=margin,seconds=time.perf_counter()-ts,**result))
                    save(family+'_joint',out);np.savez_compressed('results/witnesses/'+family+'_joint.npz',**obs)
            print(family,group,seed,len(out),sum(r['exact'] for r in out),round(time.perf_counter()-start,1))
if __name__=='__main__':main(sys.argv[1])

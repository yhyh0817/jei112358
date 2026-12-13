"""Retention = full-evaluation panel design, with kept units averaged over both references.
The full data are available at design time. No claims of prospective annotation savings.
"""
import itertools,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy import sparse
from common import save,dump
from certificate import spread,trim,TOL
BUDGETS=(24,48,98)

def matrix(v,pairs):
    a,b=pairs.T;d=v[:,:,a]-v[:,:,b];return (d[:,0]-d[:,1])/2,d.mean((0,1))

def first(mask):
    z=np.flatnonzero(mask);return int(z[0])*2 if len(z) else -1

def rank(x):return np.argsort(-x,kind='stable')

def radius(h,paid):
    left=np.ones(len(h),bool);left[paid]=False;assert left.sum()%2==0
    if not np.any(left):return np.zeros(h.shape[1:])
    return spread(h[left],axis=0)/len(h)

def swap_search(h,initial):
    """Find one feasible minimax subset. Recompute the true cost after each exchange."""
    m=len(initial);n,p=h.shape;paid=np.zeros(n,bool);paid[initial]=True;best=max(radius(h,initial));cnt=0
    for _ in range(50):
        i=np.flatnonzero(paid);j=np.flatnonzero(~paid);x=h[j];N=len(j);a=np.sort(x,axis=0);meds=a[[N//2-1,N//2]];Y=np.abs(x[:,None,:]-meds);Z=np.abs(h[i,None,:]-meds);old=Y.sum(0);d=old[None,None,:,:]-Y[None,:,:,:]+Z[:,None,:,:]
        # Evaluate both old medians to upper-bound each swapped cost. Recompute accepted costs exactly.
        upper=d.min(2).max(-1)/n;ii,jj=np.unravel_index(np.argmin(upper),upper.shape)
        if upper[ii,jj]>=best-1e-14:break
        paid[i[ii]]=False;paid[j[jj]]=True;val=max(radius(h,np.flatnonzero(paid)));assert val<=upper[ii,jj]+1e-10 and val<=best;best=val;cnt+=1
    assert int(paid.sum())==m;return np.flatnonzero(paid),best,cnt

def strengthened(h,b,initial,indiv,limit=90):
    n,p=h.shape;N=n-b;assert b>0 and N>0 and N%2==0;s=1000.;v=h*s;z=np.sort(v,axis=0);lo=z[N//2-1].copy();hi=z[N//2+b].copy();lb=float(max(indiv));candidate,cost,it=swap_search(h,initial);cap=cost*s*n;assert lb<=cost+1e-10
    # Each optimal median can be taken at a retained data point. Discard each knot where even the N closest points exceed the incumbent.
    for a in range(p):
        knots=np.unique(v[:,a]);knots=knots[(knots>=lo[a])&(knots<=hi[a])];f=np.abs(v[:,a,None]-knots[None,:]);good=np.partition(f,N-1,axis=0)[:N].sum(0)<=cap+1e-7;assert np.any(good);lo[a]=knots[good].min();hi[a]=knots[good].max()
    # Variables x_i=retain, t_j=median, residuals d_ij, R=max sum.
    m=n+p+n*p+1;ix=np.arange(n*p);r=ix//p;j=ix%p;D=n+p+ix;t=n+j;c=np.r_[np.zeros(m-1),1.];integers=np.r_[np.ones(n),np.zeros(m-n)];bounds=Bounds(np.r_[np.zeros(n),lo,np.zeros(n*p),max(0,lb*n*s-1e-7)],np.r_[np.ones(n),hi,np.full(n*p,np.inf),cap+1e-7]);rows=[];lbv=[];ubv=[]
    def add(A,L,U):rows.append(A);lbv.extend(np.broadcast_to(L,A.shape[0]));ubv.extend(np.broadcast_to(U,A.shape[0]))
    add(sparse.csr_matrix(integers[None]),b,b)
    for sign in [1,-1]:
        val=sign*v.ravel();maxdev=val-(lo[j] if sign==1 else -hi[j]);A=sparse.coo_matrix((np.r_[maxdev,sign*np.ones(n*p),np.ones(n*p)],(np.tile(ix,3),np.r_[r,t,D])),shape=(n*p,m));add(A,val,np.inf)
    floor=np.maximum(0,np.maximum(v.ravel()-hi[j],lo[j]-v.ravel()));A=sparse.coo_matrix((np.r_[floor,np.ones(n*p)],(np.tile(ix,2),np.r_[r,D])),shape=(n*p,m));add(A,floor,np.inf)
    A=sparse.coo_matrix((np.r_[np.ones(n*p),-np.ones(p)],(np.r_[j,np.arange(p)],np.r_[D,np.full(p,m-1)])),shape=(p,m));add(A,-np.inf,0)
    res=milp(c,integrality=integers,bounds=bounds,constraints=LinearConstraint(sparse.vstack(rows,format='csc'),lbv,ubv),options={'time_limit':float(limit),'mip_rel_gap':1.e-7});assert res.status in [0,1],res.message
    if res.x is not None:
        keep=np.flatnonzero(res.x[:n]>.5);assert len(keep)==b;val=max(radius(h,keep));assert abs(res.fun/(s*n)-val)<1e-7 or res.status!=0
        if val<cost:cost=val;candidate=keep
    if res.mip_dual_bound is not None and np.isfinite(res.mip_dual_bound):lb=max(lb,res.mip_dual_bound/(s*n))
    assert lb<=cost+1e-8
    return dict(lower=min(cost,lb),upper=cost,solver_status=res.status,gap=max(0,cost-lb)/max(cost,1e-15),closed=int(cost-lb<=1e-9),local_search_steps=it),candidate

def random_curve(h,orders):
    n,p=h.shape;curves=np.zeros((len(orders),n//2+1,p))
    for j in range(p):
        y=h[orders,j]
        for k in range(n//2):
            z=y[:,2*k:];mid=z.shape[1]//2;x=np.partition(z,mid,axis=1);curves[:,k,j]=(x[:,mid:].sum(1)-x[:,:mid].sum(1))/n
    return curves

def main(mode):
    z=dict(np.load('results/scores/pap.npz'));n=len(z['ids']);pairs=z['pairs'];models=z['models'];curves=[];summ=[];joint=[];transfer=[];wit={};t0=time.perf_counter();assert n==244
    for t,label in enumerate(z['targets']):
        h,mu=matrix(z['values'][0,t],pairs);H=np.stack([matrix(z['values'][cc,t],pairs)[0]for cc in range(1,4)]);rng=np.random.default_rng(237711+t);orders=np.array([rng.permutation(n) for _ in range(500)]);random=random_curve(h,orders);w={};best=np.zeros((n//2+1,6));wit[f'perms_{t}']=orders.astype(np.uint8);wit[f'random_{t}']=random
        for j,(a,b) in enumerate(pairs):
            x=h[:,j];part=trim(x);best[:,j]=np.array([r for r,_ in part])/n;seed17=trim(H[0,:,j]);w[j]=[v for _,v in part]
            chosen={'label_disagree':rank(1-z['ref_dice'][:,t]),'model_disagree':rank(z['model_dis'][:,t,j]),'prob_disagree':rank(z['prob_dis'][:,t,j]),'abs_interaction':rank(abs(x)),'centered':rank(abs(x-np.median(x)))}
            assert np.all(random[:,:,j]>=best[:,j]-1.e-10);assert np.max(np.diff(best[:,j]))<1.e-10;key=dict(target=label,a=models[a],b=models[b],mean=mu[j]);radii={p:[] for p in chosen};selections=np.zeros((n//2+1,n),bool)
            for k,(r,keep) in enumerate(part):
                bgt=2*k;selections[k,keep]=True;val=radius(x,keep);assert abs(val-r/n)<1.e-10 and len(np.unique(keep))==bgt;rnd=random[:,k,j];r0,r1,r2=np.quantile(rnd,[.05,.5,.95]);q=dict(**key,retained=bgt,fraction=bgt/n,oracle=val,random_mean=rnd.mean(),random_p05=r0,random_median=r1,random_p95=r2,random_stable=np.mean(abs(mu[j])>rnd+TOL),oracle_stable=int(abs(mu[j])>val+TOL))
                for pol,order in chosen.items():
                    d=radius(x,order[:bgt]);q[pol]=d;radii[pol].append(d);assert d>=val-1e-10
                if mode=='pair':curves.append(q)
                if bgt in BUDGETS and mode=='pair':
                    for si in (1,2):
                        y=H[si,:,j];tr=seed17[k][1];base=random_curve_budget(y,orders,bgt);wit[f'seed17_{t}_{j}_{bgt}']=tr
                        transfer.append(dict(**key,retained=bgt,design='seed17',evaluated_on=['','seed43','seed89'][si],eval_a=models[a],eval_b=models[b],transferred=radius(y,tr),oracle=trim(y)[k][0]/n,random_median=np.median(base),random_mean=base.mean()))
                    for other,(u,v) in enumerate(pairs):
                        if other==j:continue
                        transfer.append(dict(**key,retained=bgt,design='ensemble_pair',evaluated_on='disjoint_models' if len({a,b,u,v})==4 else 'one_shared_model',eval_a=models[u],eval_b=models[v],transferred=radius(h[:,other],keep),oracle=trim(h[:,other])[k][0]/n,random_median=np.median(random[:,k,other]),random_mean=random[:,k,other].mean()))
            wit[f'selected_{t}_{j}']=np.packbits(selections,axis=1);wit.update({f'{p}_{t}_{j}':o for p,o in chosen.items()});hit=abs(mu[j])>random[:,:,j]+TOL;rand_need=np.where(hit.any(1),2*np.argmax(hit,axis=1),n+1)
            summary=dict(**key,base=best[0,j],oracle_min=first(abs(mu[j])>best[:,j]+TOL),random_min_median=np.median(rand_need),random_min_mean=rand_need.mean(),**{p+'_min':first(abs(mu[j])>np.array(v)+TOL) for p,v in radii.items()});summ.append(summary)
        print(label,'computed all frontiers',round(time.perf_counter()-t0,2))
        if mode=='pair':continue
        med=np.abs(h-np.median(h,axis=0));shared={'max_centered':rank(med.max(1)),'sum_centered':rank(med.sum(1)),'label_disagree':rank(1-z['ref_dice'][:,t]),'max_model_disagree':rank(z['model_dis'][:,t].max(1))}
        for b in BUDGETS:
            k=b//2;start=time.perf_counter();candidates={key:order[:b] for key,order in shared.items()};candidates.update({f'pair{j}':w[j][k]for j in range(6)});vals={key:max(radius(h,sub))for key,sub in candidates.items()};init=min(vals,key=vals.get);stats,sel=strengthened(h,b,candidates[init],best[k]);rr=random[:,k].max(1);wit[f'common_{t}_{b}']=sel
            joint.append(dict(target=label,retained=b,seconds=time.perf_counter()-start,**stats,single_lower=max(best[k]),random_median=np.median(rr),random_mean=np.mean(rr),stable_pairs=int((radius(h,sel)+TOL<abs(mu)).sum()),**vals));print('joint',label,b,stats,round(time.perf_counter()-t0,1));save('pap_retention_joint',joint);np.savez_compressed('results/witnesses/pap_joint_retention.npz',**{k:v for k,v in wit.items()if k.startswith('common')})
    if mode=='pair':
        save('pap_retention',curves);save('pap_retention_min',summ);save('pap_retention_transfer',transfer);np.savez_compressed('results/witnesses/pap_retention.npz',**wit)

def random_curve_budget(y,orders,b):return spread(y[orders[:,b:]],axis=1)/len(y)

def test():
    rng=np.random.default_rng(4147112);cnt=ss=0
    for n in (6,8,10,12):
        for _ in range(7):
            h=rng.normal(size=(n,4));orders=np.array([rng.permutation(n)for k in range(12)]);rnd=random_curve(h,orders)
            for b in range(2,n,2):
                for j,order in enumerate(orders):assert np.allclose(rnd[j,b//2],radius(h,order[:b]),rtol=1.e-10,atol=1.e-12)
                cand=np.array(list(itertools.combinations(range(n),b)));vals=np.array([radius(h,row) for row in cand]);stats,ix=strengthened(h,b,cand[0],vals.min(0),10);assert abs(max(radius(h,ix))-vals.max(1).min())<1.e-9 and stats['closed'];cnt+=1;ss+=len(vals)
    result=dict(status='PASS',joint=cnt,exhaustive_subsets=ss,random_frontier_checks=12*cnt);print(result);dump('results/tables/retention_tests.json',result)
if __name__=='__main__':
    for mode in sys.argv[1:]:test() if mode=='test' else main(mode)

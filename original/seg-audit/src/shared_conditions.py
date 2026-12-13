"""Can exactly the same pair of assignments change the winner across all conditions?"""
import itertools,sys,time,os,datetime
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog,milp,LinearConstraint,Bounds
from common import save,dump
from certificate import assignment,dual_bound,sample_nom
T=[1e-10,.001,.005];S=1000.;W=Path('results/witnesses');D=Path('results/scores')

def data(task):
    if task=='bsds':
        for tag in ('color','gray'):
            z=np.load(D/('bsds_'+tag+'.npz'));p=np.load(D/('one_to_one_'+tag+'.npz'));assert all(np.array_equal(p[k],z[k]) for k in ['ids','readers','models']);val=np.concatenate((z['values'][...,:4],p['values'][...,:4]))
            cond=list(z['conditions'])+['1to1_'+t for t in p['conditions']];yield tag,val,cond,z['models'][:4],np.load(W/('bsds_'+tag+'.npz'))['q']
    elif task=='pap':
        z=np.load(D/'pap.npz')
        for t,name in enumerate(z['targets']):yield name,z['values'][:,t],list(z['conditions']),z['models'],np.array([122,122])
    elif task=='ima':
        from ima_eval import panel
        z=np.load(D/'ima.npz');_,ix=panel(z,'primary');V=z['values'][:,ix];V[:,ix<0]=np.nan;yield 'primary',V,list(z['conditions']),z['models'],sample_nom(ix>=0,20261212)[1]
    else:raise ValueError(task)

def groups(cond):
    return dict(seeds=[c for c,x in enumerate(cond)if x=='main' or x.startswith('seed')],metrics=[c for c,x in enumerate(cond)if not x.startswith('seed')],all=list(range(len(cond))))

def maximin(d,q,limit=5):
    # LP dual gives a convex combination and a set of unrestricted quota prices.
    C,n,m=d.shape;i,j=np.where(np.isfinite(d[0]));assert np.all(np.isfinite(d)==np.isfinite(d[0]));e=len(i);col=np.arange(e)
    eq=sp.coo_matrix((np.ones(2*e),(np.r_[i,n+j],np.tile(col,2))),shape=(n+m,e+1)).tocsc();b=np.r_[np.ones(n),q]
    A=sp.csc_matrix(np.c_[-d[:,i,j]*S,np.ones(C)]);f=np.r_[np.zeros(e),-1.];bound=[(0.,None)]*e+[(None,None)]
    lp=linprog(f,A,np.zeros(C),eq,b,bounds=bound,method='highs');assert lp.success
    w=np.maximum(-lp.ineqlin.marginals,0);w/=w.sum();p=-lp.eqlin.marginals[n:]/S
    U=(np.nanmax(np.einsum('c,cij->ij',w,d)-p,1).sum()+p@q)/n;assert abs(U+lp.fun/S/n)<1.e-8,(U,lp.fun)
    I=np.arange(n);best=-1.e6;chosen=None
    def tryit(x):
        nonlocal best,chosen
        if len(x)!=n or not np.array_equal(np.bincount(x,minlength=m),q):return
        v=d[:,I,x].mean(1).min()
        if v>best:best=v;chosen=x.copy()
    def decode(z):
        if z is None:return
        keep=z[:-1]>.5
        if np.array_equal(i[keep],I):tryit(j[keep])
    decode(lp.x);rounding=np.full((n,m),np.nan);rounding[i,j]=lp.x[:-1];tryit(assignment(rounding,q,True)[1]);status=-1;ub=U
    if best+1e-10<U:
        res=milp(f,integrality=np.r_[np.ones(e),0],bounds=Bounds(np.r_[np.zeros(e),-np.inf],np.r_[np.ones(e),np.inf]),constraints=[LinearConstraint(eq,b,b),LinearConstraint(A,-np.inf,0)],options={'time_limit':limit,'mip_rel_gap':1.e-5,'presolve':True});status=int(res.status);decode(res.x)
        if res.mip_dual_bound is not None and np.isfinite(res.mip_dual_bound):ub=-res.mip_dual_bound/S/n
    assert chosen is not None and best<=U+1.e-8;return chosen,best,U,w,p,status,ub

def test():
    rng=np.random.default_rng(309721);checked=0;paths=0
    for n,m in [(4,2),(6,3),(7,4)]:
        for _ in range(16):
            mask=rng.random((n,m))<.59;o=rng.integers(m,size=n);mask[np.arange(n),o]=True;q=np.bincount(o,minlength=m);d=rng.random((4,n,m))-.5;d[:,~mask]=np.nan;x,v,u,w,p,status,ub=maximin(d,q)
            feasible=[a for a in itertools.product(*[np.where(r)[0]for r in mask])if np.array_equal(np.bincount(a,minlength=m),q)];paths+=len(feasible);actual=max(d[:,np.arange(n),a].mean(1).min()for a in feasible);assert actual<=u+1e-11 and abs(v-actual)<1e-8;(checked:=checked+1)
    result=dict(status='PASS',checked=checked,enumerated=paths);dump('results/tables/shared_tests.json',result);print(result)

def run(task):
    cases=[];single=[];ts=time.perf_counter();out={}
    for tag,V,cond,names,q in data(task):
        n=V.shape[1];ii=np.arange(n);out[tag+'_load']=q;out[tag+'_cond']=cond
        for pair,(a,b) in enumerate(itertools.combinations(range(4),2)):
            prefix=f'{tag}_{pair}';key=dict(task=task,panel=tag,n=n,a=names[a],b=names[b],pair=pair);D=V[:,:,:,a]-V[:,:,:,b];start=time.perf_counter()
            for sign in (1,-1):
                d=sign*D;xs=[];ps=[]
                for h,cc in enumerate(cond):
                    _,x=assignment(d[h],q,True);_,_,p=dual_bound(d[h],x,True);xs.append(x);ps.append(-p);values=d[:,ii,x].mean(1);single.append({**key,'sign':sign,'source':cc,'value':values[h],**dict(zip(cond,values))})
                out[f'{prefix}_{sign}_single']=np.array(xs).astype(np.int16);out[f'{prefix}_{sign}_prices']=np.array(ps)
                for label,t in groups(cond).items():
                    if os.getenv('RESEARCH_DEADLINE'):assert time.time()<datetime.datetime.fromisoformat(os.getenv('RESEARCH_DEADLINE')).timestamp()
                    left=time.perf_counter();x,v,u,w,p,status,solver=maximin(d[t],q);idx=f'{prefix}_{sign}_{label}';out[idx]=x.astype(np.int16);out[idx+'_p']=p;out[idx+'_w']=w;values=d[:,ii,x].mean(1)
                    cases.append({**key,'sign':sign,'group':label,'conditions':len(t),'primal':v,'dual':u,'solver_status':status,'solver_upper':solver,'seconds':time.perf_counter()-left,**dict(zip(cond,values))})
            print(tag,pair,'directions',len(cases),'seconds',round(time.perf_counter()-start,2),'total',round(time.perf_counter()-ts,2))
        np.savez_compressed(W/('shared_'+task+'.npz'),**out);save('shared_'+task,cases);save('shared_transfer_'+task,single)
if __name__=='__main__':
    for job in sys.argv[1:]:test() if job=='test'else run(job)

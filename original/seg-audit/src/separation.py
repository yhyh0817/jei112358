"""Benders-style exact competitor with finite row cost changes, for full RIGA panels."""
import itertools,time,sys,math
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment,Bounds,LinearConstraint,milp
from common import save,read,dump

def extreme(X,o):
    i,j=linear_sum_assignment(-X[:,o]);a=o[j];return X[i,a].sum(),a

def force(g,u,o,H):
    # Send one edge of the all-known optimal allocation to j, then complete the cycle on readers.
    n,m=g.shape;ii=np.arange(n);G,A=extreme(g,o);v=g[ii,A];w=np.full((m,m),-np.inf);np.fill_diagonal(w,0)
    for i in range(n):w[A[i]]=np.maximum(w[A[i]],g[i]-v[i])
    for r in range(m):w=np.maximum(w,w[:,r,None]+w[None,r,:])
    assert abs(w.diagonal()).max()<1.e-8
    return G+u-v[:,None]+w[:,A].T>H+1e-7

def run(g,u,o,H,limit=15.,seed=9192):
    ts=time.perf_counter();n,m=g.shape;ii=np.arange(n);alt=np.arange(m)!=o[:,None];delta=np.maximum(0.,u-g);forced=force(g,u,o,H);assert not np.any(forced&~alt)
    variables=(~forced)&alt&(delta>0);U=np.where(forced,g,u);variables_map=np.full(g.shape,-1,int);V=int(variables.sum());variables_map[variables]=np.arange(V);n0=int(forced.sum());LB=n0;UB=n0+V;incumbent=variables|forced;count=nr=0;cuts=[];rhs=[];allocs=[];rng=np.random.default_rng(seed);masterwall=0.;seen=set()
    def cut(y):
        nonlocal LB,count
        if y.tobytes() in seen:return False
        seen.add(y.tobytes());req=U[ii,y].sum()-H
        if req<=1e-9:return False
        ids=variables_map[ii,y];ok=(ids>=0);ids=ids[ok];cc=delta[ii,y][ok];assert cc.sum()>=req-1e-8
        a=np.zeros(V);a[ids]=np.minimum(1.,cc/req);cuts.append(sparse.csr_matrix(a[None,:]));rhs.append(1.);allocs.append(y.copy())
        c=np.cumsum(np.sort(cc)[::-1]);k=1+np.searchsorted(c,req-1e-9);LB=max(LB,n0+int(k));a[ids]=1.;cuts.append(sparse.csr_matrix(a[None,:]));rhs.append(k);count+=1;return True
    peak,y=extreme(U,o)
    if peak<=H+1e-10:UB=n0;incumbent=forced.copy()
    else:
        assert cut(y)
        for h in range(12):cut(extreme(U-delta*variables*rng.random(U.shape),o)[1])
    while LB<UB and (time.perf_counter()-ts)<limit:
        integral=nr>=12;mat=sparse.vstack(cuts,format='csc');left=limit-(time.perf_counter()-ts)
        if left<=.003:break
        s=time.perf_counter();res=milp(np.ones(V),integrality=int(integral),bounds=Bounds(0.,1.),constraints=LinearConstraint(mat,np.array(rhs),np.inf),options={'time_limit':left,'mip_rel_gap':1.e-8,'presolve':True});masterwall+=time.perf_counter()-s;nr+=1
        if res.status==0:bound=res.fun
        elif res.status==1:bound=res.mip_dual_bound if integral else None
        else:raise AssertionError(res.message)
        if bound is not None and np.isfinite(bound):LB=max(LB,n0+int(np.ceil(bound-1.e-6)))
        if res.x is None:break
        x=np.zeros_like(g);x[variables]=res.x
        if integral:x=np.rint(x)
        # Any rounded point is used only after a direct assignment check of the resulting mask.
        paid=forced|(x>1e-7)
        if paid.sum()<UB and extreme(np.where(paid,g,u),o)[0]<=H+1e-10:incumbent=paid.copy();UB=int(paid.sum())
        actual,y=extreme(U-delta*x*variables,o)
        if actual<=H+1e-9 or not cut(y):
            if not integral:nr=12;continue
            break
    elapsed=time.perf_counter()-ts;assert LB<=UB and incumbent.sum()==UB and extreme(np.where(incumbent,g,u),o)[0]<=H+1e-8
    return dict(lower=LB,upper=UB,exact=int(LB==UB),forced=n0,variables=V,cuts=count,master_seconds=masterwall,seconds=elapsed),incumbent,forced,np.array(allocs,dtype=np.int8)

def test():
    rng=np.random.default_rng(8122);ct=ef=0
    for n,m in [(4,2),(5,3),(4,4)]:
        for _ in range(8):
            o=rng.permutation(np.arange(n)%m);g=rng.normal(size=(n,m));u=g+rng.random((n,m));g[np.arange(n),o]=u[np.arange(n),o]=0;G=extreme(g,o)[0];U=extreme(u,o)[0];H=G+.4*(U-G)+1e-5
            result,inc,f,ar=run(g,u,o,H,10.);alt=np.where(o[:,None]!=np.arange(m));K=len(alt[0]);kmin=K
            for i,j in zip(*alt):
                y=g.copy();y[i,j]=u[i,j];assert f[i,j]==(extreme(y,o)[0]>H+1.e-7);ef+=1
            for i in range(1<<K):
                if i.bit_count()>=kmin:continue
                y=u.copy();mask=((i>>np.arange(K))&1)>0;y[alt]=np.where(mask,g[alt],u[alt]);
                if extreme(y,o)[0]<=H:kmin=int(mask.sum())
            assert result['lower']==result['upper']==kmin,(result,kmin);ct+=1
    data={'instances':ct,'forced_screening':ef,'status':'PASS'};dump('results/tables/separation_tests.json',data);print(data)

def main():
    from multi_riga import panels
    known={(int(r['case']),r['tier']):int(r['upper'])for r in read('box_full')};out=[];w={};start=time.perf_counter()
    for j,(meta,g,none,area,o,H) in enumerate(panels()):
        if (j,'none')not in known:continue
        H+=len(o)*(.01 if meta['target']=='disc' else .03)
        for label,u in [('none',none),('area_overlap',area)]:
            res,inc,force,ar=run(g,u,o,H);assert res['lower']<=known[j,label]<=res['upper'],(j,label,res,known[j,label]);out.append(dict(case=j,tier=label,**res));save('riga_separation',out)
            for name,arr in [('paid',inc),('forced',force),('cuts',ar)]:w[f'{j}_{label}_{name}']=arr
            np.savez_compressed('results/witnesses/riga_separation.npz',**w);print(len(out),j,label,res['lower'],res['upper'],res['cuts'],round(res['seconds'],2),'total',round(time.perf_counter()-start,1))
    print('finished',len(out),sum(x['exact']for x in out))
if __name__=='__main__':
    for k in sys.argv[1:]:{'test':test,'run':main}[k]()

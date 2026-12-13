"""Alternative SCIP baseline. No known incumbent costs are supplied."""
import numpy as np,sys,time,itertools,math
from ortools.linear_solver import pywraplp
from common import save,dump,read
from separation import extreme,force
from certificate import dual_bound

def optimize(g,u,o,H,sec=15):
    start=time.perf_counter();n,r=g.shape;ii=np.arange(n);G,a=extreme(g,o);slack=H-G;assert slack>0 and np.bincount(o,minlength=r).min()>0
    vals=g[ii,a];_,_,prices=dual_bound(g,a,True);prices=prices[0]-prices;B=np.zeros((r,r))
    for x,y in itertools.permutations(range(r),2):
        m=a==x;diff=np.sort(g[m,y]-g[m,x])[::-1];B[x,y]=np.min((slack-np.cumsum(diff)+2e-9)/np.arange(1,len(diff)+1))
    for k in range(r):B=np.minimum(B,B[:,k,None]+B[None,k,:])
    L=-B[0];U=B[:,0];assert (L<=prices+1e-9).all() and (prices<=U+1e-9).all()
    fix=force(g,u,o,H);alt=o[:,None]!=np.arange(r);assert (fix<=alt).all()
    high=u-vals[:,None]+B[a,:]+3e-9;active=(high>0)&(u>g)&(~fix)&alt;coef=np.minimum(u-g,np.maximum(0,high));S=1.e4
    # A full-information dual start reveals every still-positive reduced term. Exclusion cost is not an input.
    warm=fix | (active & (u-vals[:,None]+prices[a,None]-prices>0));assert extreme(np.where(warm,g,u),o)[0]<=H+1e-9
    solver=pywraplp.Solver.CreateSolver('SCIP');assert solver.SetNumThreads(1);solver.SetTimeLimit(int(sec*1000));solver.SetSolverSpecificParametersAsString('numerics/feastol = 1e-8\n')
    p=[solver.NumVar(S*L[j],S*U[j],'')for j in range(r)];d=[solver.NumVar(0.,S*min(slack,max(0.,high[i].max())),'') for i in range(n)]
    t={};zero=solver.Objective();zero.SetOffset(float(fix.sum()));zero.SetMinimization()
    for i,j in np.ndindex(n,r):
        src=a[i];val=d[i]+p[j]-p[src]
        if j!=src:solver.Add(val>=S*(g[i,j]-vals[i]))
        if active[i,j]:
            v=solver.BoolVar('');zero.SetCoefficient(v,1.);t[i,j]=v;solver.Add(val+(S*coef[i,j])*v>=S*(u[i,j]-vals[i]))
    solver.Add(solver.Sum(d)<=S*slack);warm_d=(np.where(warm,g,u)-vals[:,None]+prices[a,None]-prices).max(1).clip(min=0)
    solver.SetHint(p+d+list(t.values()),list(S*prices)+list(S*warm_d)+[float(warm[key])for key in t]);before=time.perf_counter();status=solver.Solve();wall=time.perf_counter()-before;best=warm.copy();issue='';raw=zero.BestBound();lb=max(int(fix.sum()),math.ceil(raw-1e-6) if math.isfinite(raw) else 0)
    if status in [solver.OPTIMAL,solver.FEASIBLE]:
        z=fix.copy()
        for idx,x in t.items():z[idx]=(x.solution_value()>.5)
        score=extreme(np.where(z,g,u),o)[0]
        if score>H+1e-9:issue='invalid primal by %.12g'%(score-H)
        elif z.sum()<=best.sum():best=z
    else:issue='no candidate'
    hs,y=extreme(np.where(best,g,u),o);dual_bound(np.where(best,g,u),y,True);assert hs<=H+1e-9
    ub=int(best.sum());return dict(status=status,lower=lb,upper=ub,exact=int(lb==ub),warm=int(warm.sum()),forced=int(fix.sum()),variables=len(t),raw_bound=raw,solver_seconds=wall,seconds=time.perf_counter()-start,issue=issue),best

def test():
    rng=np.random.default_rng(8122);count=0
    for n,m in [(4,2),(5,3),(4,4)]:
        for _ in range(8):
            o=rng.permutation(np.arange(n)%m);g=rng.normal(size=(n,m));u=g+rng.random((n,m));g[np.arange(n),o]=u[np.arange(n),o]=0;G=extreme(g,o)[0];U=extreme(u,o)[0];H=G+.4*(U-G)+1.e-5
            res,pay=optimize(g,u,o,H);setx=np.where(o[:,None]!=np.arange(m));K=len(setx[0]);kmin=K
            for k in range(1<<K):
                if k.bit_count()>=kmin:continue
                v=u.copy();v[setx]=np.where((k>>np.arange(K))&1,g[setx],u[setx]);
                if extreme(v,o)[0]<=H:kmin=k.bit_count()
            assert res['lower']==res['upper']==kmin,(kmin,res);count+=1
    result=dict(status='PASS',instances=count,solver=pywraplp.Solver.CreateSolver('SCIP').SolverVersion());dump('results/tables/scip_tests.json',result);print(result)

def main():
    from multi_riga import panels
    known={(int(r['case']),r['tier']):int(r['upper']) for r in read('box_full')};out=[];masks={};t=time.perf_counter()
    for j,(meta,g,none,area,o,H) in enumerate(panels()):
        H+=len(o)*(.01 if meta['target']=='disc' else .03)
        if extreme(g,o)[0]>=H:continue
        for tier,u in [('none',none),('area_overlap',area)]:
            res,inc=optimize(g,u,o,H);k=known[j,tier];ok=int(res['lower']<=k<=res['upper']);out.append(dict(case=j,tier=tier,**res,consistent=ok));save('riga_scip',out);masks[f'{j}_{tier}']=inc;np.savez_compressed('results/witnesses/riga_scip.npz',**masks)
            print(len(out),j,tier,res['lower'],res['upper'],res['issue'],ok,round(res['seconds'],2),'total',round(time.perf_counter()-t,1))
    assert len(out)==80 and all(x['consistent']for x in out);print('complete',len(out),sum(x['exact']for x in out))
if __name__=='__main__':
    for job in sys.argv[1:]:{'test':test,'run':main}[job]()

"""Joint minimum extra evidence to establish that a particular certificate was shortest.
Only this private optimization uses the oracle. tests/public_only.py verifies the published claim.
"""
import itertools,sys,time,json,math,datetime,os
from pathlib import Path
import numpy as np
from ortools.sat import cp_model_pb2 as cp, sat_parameters_pb2 as sp
from ortools.sat.python import cp_model_helper as hp
from common import save,read,dump
from public_two import make,quota_cost,ROOT
D=10**12

def enclose(x,up):
    def f(a):
        x,y=float(a).as_integer_ratio();return -((-x*D)//y) if up else (x*D)//y
    return np.array([f(z) for z in np.ravel(x)],dtype=np.int64).reshape(np.shape(x))

def top(a,k):return np.partition(a,a.shape[1]-k,axis=1)[:,-k:]

def core(g,l,u,s,H,S,relax):
    k=S.sum()-1;n=len(g)
    if k<=0:return None
    g,l,u=[enclose(x,relax) for x in (g,l,u)];H=int(enclose(H,not relax));l[S]=g[S]
    p=np.unique(np.concatenate([s*g,s*l,s*u]));aa=[];rr=[];hh=[];pp=[]
    for start in range(0,len(p),128):
        price=p[start:start+128];v=price[:,None]*s;A=np.maximum(0,u-v);a=A-np.maximum(0,l-v);r=A-np.maximum(0,g-v)
        cap=A.sum(1)-H-1;possible=top(a,k).sum(1)>cap
        if possible.any():
            aa.append(a[possible]);rr.append(r[possible]);hh.append(cap[possible]);pp.append(price[possible])
    if not aa:return None
    a,r,cap,p=map(np.concatenate,(aa,rr,hh,pp));assert (r<=a).all()
    tr=top(r,k);slack=cap-tr.sum(1)
    if slack.min()<0:raise ValueError('rounding undecided, full information fails lower proof')
    necessary=((a-np.maximum(r,tr[:,:1]))>slack[:,None]).any(0);assert not (necessary&S).any()
    return a,r,cap,p,int(k),necessary

def sufficient(C,T):
    if C is None:return True
    a,r,cap,p,k,need=C
    if not np.all(T[need]):return False
    for j in range(0,len(cap),128):
        if (top(np.where(T,r[j:j+128],a[j:j+128]),k).sum(1)>cap[j:j+128]).any():return False
    return True

def baselines(C,u,l,S):
    x=~S;order=np.flatnonzero(x)[::-1];need=np.zeros(len(x),bool) if C is None else C[-1]
    if sufficient(C,need):x=need.copy()
    else:
        for j in order:
            if need[j]:continue
            x[j]=False
            if not sufficient(C,x):x[j]=True
    # Monotone prefixes, use binary search with the prescribed stable order.
    idx=np.flatnonzero(~S);idx=idx[np.argsort(-(u-l)[idx],kind='stable')];rank=np.full(len(S),len(S)+1);rank[idx]=np.arange(len(idx))
    i=-1;j=len(idx)
    while j-i>1:
        m=(i+j)//2
        if sufficient(C,rank<m):j=m
        else:i=m
    y=rank<j;assert sufficient(C,x) and sufficient(C,y);return x,y

def one_bound(a,r,B,k,L,U):
    # Single price, best arbitrary selection. Enumerate the kth threshold, not the subset.
    knots=np.unique(np.r_[a,r]);knots=knots[(knots>=L)&(knots<=U)];best=len(a)+1
    for j in range(0,len(knots),64):
        t=knots[j:j+64,None];initial=np.maximum(a-t,0);want=k*t[:,0]+initial.sum(1)-B
        saving=initial-np.maximum(r-t,0);ordered=np.sort(saving)[:,::-1].cumsum(1)
        req=(ordered<want[:,None]).sum(1)+1;req[want<=0]=0
        best=min(best,int(req.min()))
    assert best<=len(a);return best

class IntegerProgram:
    def __init__(self):self.model=cp.CpModelProto()
    def var(self,lo,hi):
        j=len(self.model.variables);v=self.model.variables.add();v.domain.extend([int(lo),int(hi)]);return j
    def le(self,items,val):
        c=self.model.constraints.add().linear;c.domain.extend([-(1<<62),int(val)])
        for j,m in items:
            if m:c.vars.append(int(j));c.coeffs.append(int(m))
    def minimize(self,vars):
        self.model.objective.vars.extend(vars);self.model.objective.coeffs.extend([1]*len(vars));self.model.objective.scaling_factor=1.
    def solve(self,limit):
        w=hp.SolveWrapper();w.set_parameters(sp.SatParameters(num_workers=1,random_seed=1542,max_time_in_seconds=limit));return w.solve(self.model)

def optimize(C,S,ub,limit):
    n=len(S);zero=np.zeros(n,bool);T=zero if C is None else C[-1];m=int(T.sum());fields=dict(mandatory=m,active=0,single=m,source='mandatory',price_count=0,vars=0,cons=0)
    if sufficient(C,T):return m,T,fields
    a,r,cap,prices,k,need=C;a=a.copy();a[:,need]=r[:,need]
    bad=top(a,k).sum(1)>cap;z=np.flatnonzero(bad);fields.update(active=len(z),price_count=len(cap));a=a[z];r=r[z];cap=cap[z];prices=prices[z]
    L=top(r,k)[:,0];U=top(a,k)[:,0];assert np.all(L<=U)
    independent=np.array([one_bound(v,w,h,k,l,t) for v,w,h,l,t in zip(a,r,cap,L,U)]);lb=m+int(independent.max());fields.update(single=lb,price_lb=int(prices[independent.argmax()]))
    assert lb<=ub.sum()
    if lb==ub.sum():fields['source']='one_price';return lb,ub,fields
    useful=((a>r)&(a>L[:,None])).any(0);assert not np.any(useful&(S|need));ip=IntegerProgram();ys={i:ip.var(0,1) for i in np.flatnonzero(useful)}
    # The lower bound is exact for one price. Joint optimization enforces all prices at once.
    ip.le([(i,-1) for i in ys.values()],m-lb);ip.le([(i,1) for i in ys.values()],int(ub.sum())-m)
    for i,j in ys.items():ip.model.solution_hint.vars.append(j);ip.model.solution_hint.values.append(int(ub[i]))
    for v,w,h,l,t in zip(a,r,cap,L,U):
        theta=ip.var(l,t);large=(w>=t)&(v>l);mid=(~large)&(v>l);coeff=[(theta,k-int(large.sum()))];rhs=int(h-v[large].sum())
        for j in np.flatnonzero(large&(v>w)):coeff.append((ys[j],int(w[j]-v[j])))
        for j in np.flatnonzero(mid):
            y=ip.var(0,v[j]-l);terms=[(theta,-1),(y,-1)]
            if v[j]>w[j]:terms.append((ys[j],w[j]-v[j]))
            ip.le(terms,-v[j]);coeff.append((y,1))
        ip.le(coeff,rhs)
    ip.minimize(list(ys.values()));out=ip.solve(limit);fields.update(vars=len(ip.model.variables),cons=len(ip.model.constraints),source='cp_sat',cp_status=cp.CpSolverStatus.Name(out.status),cp_wall=out.wall_time)
    if out.status in (cp.INFEASIBLE,cp.MODEL_INVALID):raise AssertionError(str(out)[:400])
    if out.status in (cp.OPTIMAL,cp.FEASIBLE):
        X=need.copy()
        for i,j in ys.items():X[i]=out.solution[j]
        assert sufficient(C,X) and X.sum()<=ub.sum();ub=X
    return max(lb,m+int(math.ceil(out.best_objective_bound-1e-6))),ub,fields

def solve(g,l,u,s,H,S,limit=45):
    t=time.perf_counter();easy=core(g,l,u,s,H,S,True);strict=core(g,l,u,s,H,S,False);rev,wide=baselines(strict,u,l,S);t1=time.perf_counter();base=min((rev,wide),key=np.sum)
    lb,T,fields=optimize(easy,S,base,limit)
    if not sufficient(strict,T):T=base;fields['rounding_fallback']=1
    assert sufficient(strict,T) and not np.any(T&S) and lb<=T.sum()
    return dict(**fields,all_extra=int((~S).sum()),reverse=int(rev.sum()),width=int(wide.sum()),extra_lower=lb,extra_upper=int(T.sum()),proved=int(lb==T.sum()),setup_baseline=t1-t,solve=time.perf_counter()-t1),T

def tests():
    # Independent enumeration of all price-free completions through explicit balanced switches.
    rng=np.random.default_rng(146295);count=subsets=joint=0;hist={}
    for n in range(2,10):
        sets=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);countR=sets.sum(1)
        for rep in range(40):
            s=rng.permutation(np.where(np.arange(n)<=rep%(n-1),1,-1));legal=sets[sets@s==0]
            g=rng.integers(-3,7,n)/8;l=g-rng.integers(0,10,n)/8;u=g+rng.integers(0,9,n)/8
            H=(legal@g).max()+rng.random()*((legal@u).max()-(legal@g).max())+1/65536
            b,S,p,c=quota_cost(g,u,s,H);r,T=solve(g,l,u,s,H,S);hist[r['source']]=hist.get(r['source'],0)+1
            candidates=sets[countR<b];subset=sets[~sets[:,S].any(1)];best=n+1
            for D0 in subset:
                if D0.sum()>=best:continue
                x=np.where(D0|S,g,l);valid=(np.where(candidates,x,u)@legal.T).max(1)<=H;subsets+=1
                if not valid.any():best=int(D0.sum())
            assert r['extra_lower']==r['extra_upper']==best and r['reverse']>=best and r['width']>=best
            count+=1;joint+=int(best>r['mandatory'])
    result=dict(status='PASS',trials=count,subsets=subsets,joint_needed=joint,solved_by=hist);print(result);dump('results/tables/supplement_tests.json',result)

def test_joint():
    # Stress the top-k model independently, including cases in which no single price suffices.
    rng=np.random.default_rng(815361);tested=cp_calls=0
    for n in range(4,11):
        sets=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);counts=sets.sum(1)
        for rep in range(35):
            m=int(rng.integers(2,12));k=int(rng.integers(1,n));r=rng.integers(0,9,(m,n));a=r+rng.integers(0,11,(m,n));tr=top(r,k);gap=top(a,k).sum(1)-tr.sum(1);cap=tr.sum(1)+(gap*rng.uniform(.3,.85,m)).astype(int)
            need=((a-np.maximum(r,tr[:,:1]))>(cap-tr.sum(1))[:,None]).any(0);C=a,r,cap,np.arange(m),k,need
            lb,T,fields=optimize(C,np.zeros(n,bool),np.ones(n,bool),10)
            best=n
            for j in range(0,len(sets),64):
                scores=np.sort(np.where(sets[j:j+64,None,:],r,a),axis=2)[:,:,-k:].sum(2);ok=(scores<=cap).all(1)
                if ok.any():best=min(best,int(counts[j:j+64][ok].min()))
            assert lb==T.sum()==best,(lb,T.sum(),best);tested+=1;cp_calls+=int(fields['source']=='cp_sat')
    result=dict(status='PASS',trials=tested,cp_calls=cp_calls);print(result);dump('results/tables/supplement_joint_tests.json',result)

def run(family,limit=45,start=0):
    name='supplement_'+family;prev=read('public_two_'+family);out=ROOT/(family+'_extended');out.mkdir(exist_ok=True);start=int(start);rows=[] if not start else [r for r in read(name) if int(r['task'])<start];t=time.perf_counter()
    for j,(meta,g,l,u,s,H) in enumerate(make(family)):
        if j<start:continue
        if time.time()>datetime.datetime.fromisoformat(os.environ.get('RESEARCH_DEADLINE','2099-01-01T00:00:00+08:00')).timestamp():raise TimeoutError('deadline')
        if meta['flip'] or meta['tie']:continue
        with np.load(ROOT/family/f'{j}.npz') as z:pkg={k:z[k] for k in z.files}
        S=pkg['S'];assert np.array_equal(pkg['s'],s) and np.array_equal(pkg['released'][S],g[S]) and float(pkg['H'])==H
        r,T=solve(g,l,u,s,H,S,float(limit));assert int(prev[j]['task'])==j and int(prev[j]['cost'])==S.sum() and int(prev[j]['mandatory'])==r['mandatory']
        pkg.update(released=np.where(T|S,g,np.nan),lower_cost=S.sum());np.savez_compressed(out/f'{j}.npz',**pkg)
        ans={**prev[j],**r};rows.append(ans);save(name,rows)
        print(f"{j:4}  {int(S.sum()):4}/{len(g):4}   +{r['extra_lower']}..{r['extra_upper']}  rev {r['reverse']}  width {r['width']}  {r['source']}  {r['active']}   {r['solve']:.3f}s   elapsed {time.perf_counter()-t:.2f}")
    print('end',len(rows),sum(int(r['proved']) for r in rows),time.perf_counter()-t)
if __name__=='__main__':
    if sys.argv[1]=='test':tests();test_joint()
    else:run(*sys.argv[1:])

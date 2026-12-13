"""Independent decision formulation. Restrict order-statistic thresholds by the extra budget.
A finite lazy cut is a whole price, encoded by a union of weighted deviation balls.
"""
from supplement import *

def deviations(v,w,B,k,h,C):
    # v,w include fixed entries. C contains exactly the allowed variables.
    n=len(v);lo=max(np.partition(w,n-k)[n-k],np.partition(v,max(0,n-k-h))[n-k-h] if k+h<=n else -1);hi=np.partition(v,n-k)[n-k]
    theta=np.unique(np.r_[v,w]);theta=theta[(theta>=lo)&(theta<=hi)]
    rewards=np.maximum(v-theta[:,None],0);want=k*theta+rewards.sum(1)-B
    delta=(rewards[:,C]-np.maximum(w[C]-theta[:,None],0));P=np.partition(delta,len(C)-h,axis=1)[:,-h:];slack=P.sum(1)-want;ok=slack>=0
    if not ok.any():return None
    diff=delta[ok]-P[ok,:1];slack=slack[ok]
    # With sum(x)=h we have sum_pos(diff) - diff @ x <= slack.
    # Clamp each individual excess and deficit, then divide by their gcd.
    coeff=np.clip(diff,-slack[:,None]-1,slack[:,None]+1)
    rhs=slack-np.maximum(0,coeff).sum(1);den=np.maximum(1,np.gcd.reduce(coeff,axis=1));M=np.column_stack((-coeff//den[:,None],rhs//den))
    return np.unique(M,axis=0),delta[ok],slack

def add_price(ip,ys,M):
    if len(M)>1:
        z=[ip.var(0,1) for row in M];ip.le([(i,-1) for i in z],-1);ip.le([(i,1) for i in z],1)
    for j,row in enumerate(M):
        ip.le(zip(ys,row[:-1]),row[-1])
        if len(M)>1:ip.model.constraints[-1].enforcement_literal.append(z[j])

def decision(C,free,h,deadline):
    # h is extra count excluding necessary items. Budget 'up to' can always be padded.
    a,r,cap,p,k,need=C;candidate=need.copy();trace=[];stats={'solves':0,'balls':0,'prices':0,'wall_cp':0.,'method':'full'}
    if sufficient(C,candidate):return True,candidate,stats
    if h<=0:return False,None,stats
    if h>=len(free):
        candidate[free]=True;assert sufficient(C,candidate);return True,candidate,stats
    ip=IntegerProgram();ys=[ip.var(0,1)for i in free];ip.le([(i,1)for i in ys],h);ip.le([(i,-1)for i in ys],-h)
    left=np.ones(len(cap),bool)
    # Start with a standalone maximizer and then add entire violated prices, checking each candidate directly.
    while True:
        remaining=deadline-time.perf_counter()
        if remaining<=0:stats['method']='time';return None,None,stats
        diff=top(np.where(candidate,r,a),k).sum(1)-cap
        if diff.max()<=0:return True,candidate,stats
        assert not np.any(diff[~left]>0)
        worst=int(np.argmax(diff));batch=[worst];others=np.flatnonzero((diff>0)&(p*p[worst].astype(float)<0))
        if len(others):batch.append(int(others[diff[others].argmax()]))
        first=None
        for row in batch:
            z=deviations(a[row],r[row],cap[row],k,h,free);stats['prices']+=1;left[row]=False
            if z is None:stats['method']='single';return False,None,stats
            M,d,sl=z;stats['balls']+=len(M);add_price(ip,ys,M)
            if first is None:first=free[np.argsort(-d[sl.argmax()],kind='stable')[:h]]
        if stats['solves']==0:
            candidate=need.copy();candidate[first]=True
            if sufficient(C,candidate):stats['method']='single';return True,candidate,stats
        remaining=deadline-time.perf_counter()
        if remaining<=0:stats['method']='time';return None,None,stats
        res=ip.solve(remaining);stats['solves']+=1;stats['wall_cp']+=res.wall_time;stats['method']='union'
        if res.status==cp.INFEASIBLE:return False,None,stats
        if res.status==cp.MODEL_INVALID:raise ValueError(res.solution_info)
        if res.status==cp.UNKNOWN:stats['method']='time';return None,None,stats
        candidate=need.copy();candidate[free]=np.asarray(res.solution[:len(free)],bool);assert candidate.sum()==h+need.sum()

def reduce(C):
    a,r,cap,p,k,need=C;a=a.copy();a[:,need]=r[:,need];bad=top(a,k).sum(1)>cap;a,r,cap,p=(x[bad] for x in (a,r,cap,p));L=top(r,k)[:,0];use=((a>r)&(a>L[:,None])).any(0);free=np.flatnonzero(use);a[:,~use]=r[:,~use]
    return (a,r,cap,p,k,need),free

def tests_strong():
    rng=np.random.default_rng(721376);cases=joint=0
    for n in range(4,12):
        sets=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);counts=sets.sum(1)
        for rep in range(35):
            m=int(rng.integers(2,13));k=int(rng.integers(1,n));r=rng.integers(0,9,(m,n));a=r+rng.integers(0,13,(m,n));tr=top(r,k);gap=top(a,k).sum(1)-tr.sum(1);cap=tr.sum(1)+(gap*rng.uniform(.25,.9,m)).astype(int)
            need=((a-np.maximum(r,tr[:,:1]))>(cap-tr.sum(1))[:,None]).any(0);C=a,r,cap,np.arange(m)-m//2,k,need
            best=n
            for j in range(0,len(sets),64):
                scores=np.sort(np.where(sets[j:j+64,None,:],r,a),axis=2)[:,:,-k:].sum(2);ok=(scores<=cap).all(1)
                if ok.any():best=min(best,int(counts[j:j+64][ok].min()))
            assert best>=need.sum();cases+=1
            if best==need.sum():assert sufficient(C,need);continue
            D,idx=reduce(C)
            for b in (best-1,best):
                feasible,T,stats=decision(D,idx,b-int(need.sum()),time.perf_counter()+5);joint+=stats['solves']
                assert feasible==(b==best),(b,best,stats)
                if feasible:assert sufficient(C,T) and T.sum()==best
    result=dict(status='PASS',instances=cases,sat_calls=joint);print(result);dump('results/tables/supplement_strong_tests.json',result)

def compute(g,l,u,s,H,S,limit=45):
    t=time.perf_counter();easy=core(g,l,u,s,H,S,True);strict=core(g,l,u,s,H,S,False);rev,wide=baselines(strict,u,l,S);t1=time.perf_counter();base=min((rev,wide),key=np.sum);deadline=t1+float(limit);hist=[]
    necessary=easy[-1].copy() if easy is not None else np.zeros(len(g),bool);m=lb=single=int(necessary.sum());source='mandatory';active=0;best=base.copy();nvar=0
    if sufficient(easy,necessary):
        if sufficient(strict,necessary):best=necessary
        else:source='rounding'
    else:
        D,idx=reduce(easy);a,r,B,P,k,need=D;active=len(P);nvar=len(idx);L=top(r,k)[:,0];U=top(a,k)[:,0];source='one_price'
        for j in range(len(P)):
            lb=max(lb,m+one_bound(a[j],r[j],B[j],k,L[j],U[j]))
            if lb==best.sum():break
        single=lb
        while lb<best.sum():
            h=int((lb+best.sum()-1)//2)
            st,Y,stats=decision(D,idx,h-m,deadline);hist.append(dict(budget=h,verdict=st,**stats));source=stats['method']
            if st is None:break
            if st:
                assert sufficient(easy,Y) and Y.sum()<=h
                if not sufficient(strict,Y):source='rounding';break
                best=Y
            else:lb=h+1
    assert lb<=best.sum() and sufficient(strict,best) and not (S&best).any()
    result=dict(all_extra=int((~S).sum()),reverse=int(rev.sum()),width=int(wide.sum()),mandatory=m,single=single,active=active,source=source,decision_vars=nvar,extra_lower=int(lb),extra_upper=int(best.sum()),proved=int(lb==best.sum()),setup_baseline=t1-t,solve=time.perf_counter()-t1,calls=sum(i['solves'] for i in hist),balls=sum(i['balls'] for i in hist),cuts=sum(i['prices'] for i in hist))
    return result,best,hist

def run_strong(family,limit='45',start='0',label='strong'):
    name='supplement_'+label+'_'+family;prev=read('public_two_'+family);out=ROOT/(family+'_'+label);out.mkdir(exist_ok=True);start=int(start);rows=[] if not start else [r for r in read(name) if int(r['task'])<start];t=time.perf_counter()
    for j,(meta,g,l,u,s,H) in enumerate(make(family)):
        if j<start:continue
        if time.time()>datetime.datetime.fromisoformat(os.environ.get('RESEARCH_DEADLINE','2099-01-01T00:00:00+08:00')).timestamp():raise TimeoutError('deadline')
        if meta['flip'] or meta['tie']:continue
        with np.load(ROOT/family/f'{j}.npz') as z:pkg={k:z[k] for k in z.files}
        S=pkg['S'];assert np.array_equal(pkg['s'],s) and np.array_equal(pkg['released'][S],g[S]) and float(pkg['H'])==H
        r,T,hist=compute(g,l,u,s,H,S,float(limit));assert int(prev[j]['task'])==j and int(prev[j]['cost'])==S.sum() and int(prev[j]['mandatory'])==r['mandatory']
        pkg.update(released=np.where(T|S,g,np.nan),lower_cost=S.sum());np.savez_compressed(out/f'{j}.npz',**pkg);dump(out/f'{j}.json',hist)
        ans={**prev[j],**r};rows.append(ans);save(name,rows)
        print(f"{j:4}  {int(S.sum()):4}/{len(g):4}   +{r['extra_lower']}..{r['extra_upper']}  rev {r['reverse']}  width {r['width']}  {r['source']}  {r['active']}   {r['solve']:.3f}s   elapsed {time.perf_counter()-t:.2f}")
    print('end',len(rows),sum(int(r['proved']) for r in rows),time.perf_counter()-t)
if __name__=='__main__':
    if sys.argv[1]=='test':tests_strong()
    else:run_strong(*sys.argv[1:])

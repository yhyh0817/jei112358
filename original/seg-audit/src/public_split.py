"""Frozen two-side split method and ten permutation-deletion controls."""
from supplement_tight import *

def split_solve(g,l,u,s,H,S,limit):
    ts=time.perf_counter();C=core(g,l,u,s,H,S,True);strict=core(g,l,u,s,H,S,False);rev,wide=baselines(strict,u,l,S);best=min((rev,wide),key=np.sum).copy();start=time.perf_counter();deadline=start+float(limit)
    need=C[-1] if C is not None else np.zeros(len(g),bool);m=int(need.sum());single=lb=split=m;hi=int(best.sum());hist=[];source='mandatory';active=0
    if sufficient(C,need):
        if sufficient(strict,need):best=need.copy();hi=m
        else:source='rounding'
    else:
        D,idx=reduce(C);a,r,cap,p,k,necessary=D;assert (necessary==need).all();active=len(p);b,T=split_lower(D,idx,s);env=T.max(0);pl=(s[idx]>0).sum();mi=len(idx)-pl;counts=np.arange(pl+1)
        single=int((T+counts[None,:]+(T>mi)*(len(g)+10)).min(1).max())+m;lb=split=int(b)+m;assert m<=single<=lb<=hi;source='split_bound'
        while lb<hi:
            h=(lb+hi-1)//2;available=np.flatnonzero((env+counts<=h-m)&(h-m-counts<=mi));feasible=False
            for first in available:
                clock=time.perf_counter();x,X,stats=try_split(D,idx,s,[int(first),int(h-m-first)],deadline);hist.append(dict(budget=h,first=first,ok=x,time=time.perf_counter()-clock,**stats));source='split_decision'
                if x is None:source='time';feasible=None;break
                if x:
                    if not sufficient(strict,X):source='rounding';feasible=None;break
                    assert X.sum()==h and not np.any(S&X);best=X;hi=h;feasible=True;break
            if feasible is None:break
            if not feasible:lb=h+1
    assert best.sum()==hi>=lb and sufficient(strict,best) and not np.any(S&best)
    res=dict(mandatory=m,active=active,all_extra=int((~S).sum()),single=single,split=split,reverse=int(rev.sum()),width=int(wide.sum()),extra_lower=lb,extra_upper=hi,proved=int(lb==hi),source=source,setup_baseline=start-ts,solve=time.perf_counter()-start,calls=sum(q['calls']for q in hist),cuts=sum(q['nprice'] for q in hist))
    return res,best,hist,strict

def orders(C,S,seed,trials):
    n=len(S);rng=np.random.default_rng(seed);need=C[-1] if C is not None else np.zeros(n,bool)
    if sufficient(C,need):return np.full(trials,int(need.sum()))
    out=[]
    for i in range(trials):
        x=~S
        for j in rng.permutation(np.flatnonzero(~(S|need))):
            x[j]=False
            if not sufficient(C,x):x[j]=True
        assert sufficient(C,x);out.append(x.sum())
    return np.asarray(out,int)

def run_split(family,limit='45',start='0',tag='split',ids=None):
    name='supplement_'+tag+'_'+family;prev=read('public_two_'+family);out=ROOT/(family+'_'+tag);out.mkdir(exist_ok=True);start=int(start);rows=[] if not start else [r for r in read(name) if int(r['task'])<start];t=time.perf_counter()
    for j,(meta,g,l,u,s,H) in enumerate(make(family)):
        if j<start or (ids is not None and j not in ids):continue
        if time.time()>datetime.datetime.fromisoformat(os.environ.get('RESEARCH_DEADLINE','2099-01-01T00:00:00+08:00')).timestamp():raise TimeoutError('deadline')
        if meta['flip'] or meta['tie']:continue
        with np.load(ROOT/family/f'{j}.npz') as z:pkg={k:z[k] for k in z.files}
        S=pkg['S'];assert np.array_equal(pkg['s'],s) and np.array_equal(pkg['released'][S],g[S]) and float(pkg['H'])==H
        r,T,hist,C=split_solve(g,l,u,s,H,S,float(limit));assert int(prev[j]['task'])==j and int(prev[j]['cost'])==S.sum() and int(prev[j]['mandatory'])==r['mandatory']
        pkg.update(released=np.where(T|S,g,np.nan),lower_cost=S.sum());np.savez_compressed(out/f'{j}.npz',**pkg);dump(out/f'{j}.json',hist)
        t0=time.perf_counter();random=orders(C,S,131412+j,10);assert r['extra_lower']<=min(random)
        ans={**prev[j],**r,**{f'del_{k}':int(x) for k,x in enumerate(random)},'del_median':np.median(random),'del_min':min(random),'del_time':time.perf_counter()-t0};rows.append(ans);save(name,rows)
        print(f"{j:4} {S.sum():4}/{len(S):4} +{r['extra_lower']}..{r['extra_upper']}  split {r['split']}  del {np.median(random)}  {r['source']}  {r['solve']:.3f}s   elapsed {time.perf_counter()-t:.2f}")
    print('end',len(rows),sum(int(r['proved']) for r in rows),time.perf_counter()-t)
if __name__=='__main__':run_split(*sys.argv[1:])

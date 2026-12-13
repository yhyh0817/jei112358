"""Simultaneous proof and disclosure of minimum proof size. Secondary analysis only.
Two conservative directed roundings. Interval output on timeout or uncertified boundary.
"""
from public_split import *
from public_choice import choice

def roots(g,l,u,s,H,b):
    # Necessary conditions for the primary proof use cheaper losses and a higher tolerance.
    G,U=enclose(g,False),enclose(u,False);p=np.unique(np.r_[G*s,U*s]);v=p[:,None]*s;A=np.maximum(0,U-v);r=A-np.maximum(0,G-v);req=A.sum(1)-int(enclose(H,True));ok=top(r,b).sum(1)>=req;assert ok.any()
    r,req,p=r[ok],req[ok],p[ok];n=len(g);order=np.sort(r,axis=1)[:,::-1];slack=order[:,:b].sum(1)-req;force=(r-order[:,b,None]>slack[:,None]);eligible=(order[:,b-1,None]-r<=slack[:,None]);assert (force<=eligible).all()
    # Challenge to a claimed minimum uses costlier losses and a lower tolerance.
    G,L,U=(enclose(x,True)for x in (g,l,u));k=b-1;prices=np.unique(np.r_[G*s,L*s,U*s]);v=prices[:,None]*s;m=np.maximum(0,U-v);cap=m.sum(1)-int(enclose(H,False))-1;actual=m-np.maximum(0,G-v);low=m-np.maximum(0,L-v);tr=top(actual,k);free=cap-tr.sum(1);assert free.min()>=0
    M=((low-np.maximum(actual,tr[:,:1]))>free[:,None]).any(0);F=force.all(0);need=M|F
    C=(low,actual,cap,prices,k,need)
    # For equal primary size b, sum_i x_i=b. Use deviation from bth coefficient to avoid large integers.
    diff=r-order[:,b-1,None];ext=np.clip(diff,-slack[:,None]-1,slack[:,None]+1);coeff=-ext;rhs=slack-np.maximum(ext,0).sum(1)
    return (r,req,p,force,eligible,M,F,coeff,rhs),C

def assess(PR,b,W):
    r,req,p,*_=PR
    if W.sum()<b:return None
    best=top(r[:,W],b).sum(1)-req
    if best.max()<0:return None
    R=np.flatnonzero(W);S=np.zeros_like(W);S[R[np.argsort(-r[best.argmax(),R],kind='stable')[:b]]]=True;return S

def paid_splits(PR,b,need,idx,s,U):
    r,req,p,force,eligible,M,F,coeff,rhs=PR;P=idx[s[idx]>0];N=idx[s[idx]<0];sc=U-int(need.sum());y1=[];y2=[];pool=[]
    if sc<0:return []
    if not len(r):return []
    # Necessary aggregate feasibility of each quota split on the primary side. Retrieve a best candidate in the same pass.
    store=r[:,need];a=np.argsort(-r[:,P],kind='stable');z=np.argsort(-r[:,N],kind='stable');x=np.arange(len(r))[:,None];cand=[]
    for q in range(max(0,sc-len(N)),min(len(P),sc)+1):
        w=sc-q;J=P[a[:,:q]];K=N[z[:,:w]];vals=np.concatenate([store,r[x,J],r[x,K]],axis=1);margin=top(vals,b).sum(1)-req;valid=np.flatnonzero(margin>=0)
        if len(valid):
            pick=margin.argmax();plan=need.copy();plan[J[pick]]=True;plan[K[pick]]=True;cand.append((q,w,valid,plan))
    return cand

def raw_reduce(C):
    a,r,B,p,k,need=C;a=a.copy();a[:,need]=r[:,need];ok=top(a,k).sum(1)>B;return (a[ok],r[ok],B[ok],p[ok],k,need),np.flatnonzero(~need)

def initial(PR,C,b,s):
    r,req,p,force,eligible,M,F,coeff,rhs=PR;Q,idx=raw_reduce(C);low,real,cap,price,k,need=Q
    # All mandatory elements that cannot share some admissible primary set are paid as extras.
    I=np.flatnonzero(need);J=np.flatnonzero(~need);A=np.c_[np.zeros(len(r),np.int64),np.sort(r[:,I],axis=1)[:,::-1].cumsum(1)];B=np.c_[np.zeros(len(r),np.int64),np.sort(r[:,J],axis=1)[:,::-1].cumsum(1)]
    for number in range(min(b,len(I)),max(-1,b-len(J)-1),-1):
        if (A[:,number]+B[:,b-number]>=req).any():break
    else:raise ValueError('primary infeasible')
    root_lb=b+len(I)-number;lb,T=(split_lower(Q,idx,s) if len(cap) else (0,None));return max(root_lb,lb+len(I)),Q,idx,T,dict(primary_prices=len(p),public_forced=int(M.sum()),primary_forced=int(F.sum()),forced_union=len(I),combined_bound=root_lb-b,split_bound=lb+len(I)-b)

def global_feasible(PR,Q,idx,b,s,U,T,deadline):
    r,req,p,force,eligible,M,F,coeff,rhs=PR;low,actual,cap,prices,k,need=Q;n=len(s);groups=[np.flatnonzero(s[idx]==a) for a in (1,-1)];record=dict(splits=0,cuts=0,cp=0,cptime=0.,trials=0)
    if time.perf_counter()>deadline:return None,None,None,record
    for left,right,valid,plan in paid_splits(PR,b,need,idx,s,U):
        if T is not None and T[:,left].max()>right:continue
        record['splits']+=1
        if sufficient(Q,plan):return True,plan,assess(PR,b,plan),record
        # W selects released slots, X the b-member primary set nested inside W.
        ip=IntegerProgram();ys=[ip.var(0,1) for _ in idx];counts=[left,right]
        for ids,cnt in zip(groups,counts):ip.le([(ys[y],1)for y in ids],cnt);ip.le([(ys[y],-1)for y in ids],-cnt)
        forced=force[valid].all(0);allow=eligible[valid].any(0);xs=[ip.var(f,a)for f,a in zip(forced,allow)];ip.le([(x,1)for x in xs],b);ip.le([(x,-1)for x in xs],-b)
        for i,j in enumerate(idx):ip.le([(xs[j],1),(ys[i],-1)],0)
        rows=np.unique(np.c_[coeff[valid],rhs[valid]],axis=0);add_price(ip,xs,rows)
        used=np.zeros(len(cap),bool);cand=plan
        while True:
            if time.perf_counter()>deadline:return None,None,None,record
            diff=top(np.where(cand,actual,low),k).sum(1)-cap
            if diff.max()<=0:
                S=assess(PR,b,cand);assert S is not None;return True,cand,S,record
            assert not np.any(diff[used]>0);batch=[int(diff.argmax())];others=np.flatnonzero((diff>0)&((prices>0)!=(prices[batch[0]]>0)))
            if len(others):batch.append(int(others[diff[others].argmax()]))
            stop=False
            for j in batch:
                used[j]=True;pack=conditional(low[j],actual[j],cap[j],k,idx,groups,counts);record['cuts']+=1
                if pack is None:stop=True;break
                mat,prop=pack;add_price(ip,ys,mat)
                alt=need.copy();alt[idx[prop]]=True;record['trials']+=1
                if sufficient(Q,alt):
                    X=assess(PR,b,alt)
                    if X is not None:return True,alt,X,record
            if stop:break
            lefttime=deadline-time.perf_counter()
            if lefttime<=0:return None,None,None,record
            res=ip.solve(lefttime);record['cp']+=1;record['cptime']+=res.wall_time
            if res.status==cp.INFEASIBLE:break
            if res.status==cp.UNKNOWN:return None,None,None,record
            if res.status==cp.MODEL_INVALID:raise RuntimeError(res.solution_info)
            cand=need.copy();cand[idx]=np.asarray(res.solution[:len(idx)],bool);assert cand.sum()==U and assess(PR,b,cand) is not None
    return False,None,None,record

def optimize_global(g,l,u,s,H,S,T,seconds=60):
    start=time.perf_counter();deadline=start+seconds;U=S|T;b=int(S.sum());n=len(g);ub0=ub=int(U.sum());hist=[];meta={};lb=b
    if ub>b and 1<b<n:
        PR,C=roots(g,l,u,s,H,b);lb,Q,idx,tab,meta=initial(PR,C,b,s);assert lb<=ub
        while lb<ub:
            fee=(lb+ub-1)//2;ok,W,X,info=global_feasible(PR,Q,idx,b,s,fee,tab,deadline);hist.append(dict(trying=fee,ok=ok,**info))
            if ok is None:break
            if ok:
                assert W.sum()==fee and X.sum()==b and W[X].all()
                if quota_cost(np.where(X,g,u),u,s,H)[0]!=b or quota_cost(np.where(W,g,l),u,s,H)[0]!=b:meta['ambiguous']=1;break
                U=W;S=X;ub=fee
            else:lb=fee+1
    assert lb<=ub and U[S].all() and U.sum()==ub and S.sum()==b
    meta.update(primary=b,previous_extra=ub0-b,global_lb=lb-b,global_ub=ub-b,proved=int(ub==lb),decisions=len(hist),cp_calls=sum(h['cp']for h in hist),seconds=time.perf_counter()-start)
    return meta,S,U,hist

def small():
    rng=np.random.default_rng(49771);checks=trials=solves=cases=0
    for n in range(2,11):
        sets=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);size=sets.sum(1);writes=np.arange(n)
        for rep in range(65):
            s=rng.permutation(np.where(writes<=rep%(n-1),1,-1));legal=sets[sets@s==0];g=rng.integers(-3,18,n)/8;l=g-rng.integers(0,14,n)/8;u=g+rng.integers(0,13,n)/8
            H=(legal@g).max()+rng.random()*((legal@u).max()-(legal@g).max())+1/65536
            b,S,t,v=quota_cost(g,u,s,H);actual=(np.where(sets,g,u)@legal.T).max(1);primaries=sets[(size==b)&(actual<=H)];assert len(primaries)>0 and not np.any((actual<=H)&(size<b))
            if b<=1:T=np.zeros_like(S)
            else:T=~S
            r,Z,U,hist=optimize_global(g,l,u,s,H,S,T,5);solves+=r['cp_calls'];cases+=int(r['global_ub']>0)
            cut=sets[size==b-1];minpack=n
            # Enumerate all partial records, then every possibly cheaper proof and legal load assignment.
            for W in sets[size>=b]:
                if not np.any(W[None,:].__and__(primaries).sum(1)==b):continue
                checks+=1;x=np.where(W,g,l);possible=np.any((np.where(cut,x,u)@legal.T).max(1)<=H)
                if not possible:minpack=min(minpack,int(W.sum()))
            assert minpack==b+r['global_lb']==b+r['global_ub']==U.sum(),(n,b,r,minpack);assert (np.all(primaries==Z,axis=1)).any() and np.all(U[Z]);trials+=1
    d=dict(status='PASS',instances=trials,public_candidates=checks,positive_surcharge=cases,integer_calls=solves);print(d);dump('results/tables/public_global_tests.json',d)

def run_global(family,limit='60',start='0',end='100000',tag='global'):
    start,end=int(start),int(end);res={int(x['task']):x for x in read('public_choice_'+family)};w=dict(np.load(ROOT/(family+'_choice.npz')));savepath=ROOT/(family+'_'+tag);savepath.mkdir(exist_ok=True);rows=[];t0=time.perf_counter();name='public_'+tag+'_'+family
    if start>0 and (Path('results/tables')/(name+'.csv')).exists():rows=[x for x in read(name) if int(x['task'])<start]
    for j,(desc,g,l,u,s,H) in enumerate(make(family)):
        if j>=end:break
        if j not in res or j<start:continue
        if time.time()>datetime.datetime.fromisoformat(os.environ.get('RESEARCH_DEADLINE','2099-01-01T00:00:00+08:00')).timestamp():raise TimeoutError('deadline')
        val=res[j]
        if int(val['alternative_ub'])<int(val['primary_ub']):S=w[f'S_{j}'];T=w[f'T_{j}']
        else:
            with np.load(ROOT/(family+'_split')/f'{j}.npz')as f:S=f['S'];T=np.isfinite(f['released'])&~S
        assert quota_cost(np.where(S,g,u),u,s,H)[0]==S.sum()==quota_cost(np.where(S|T,g,l),u,s,H)[0]
        r,X,Y,hist=optimize_global(g,l,u,s,H,S,T,float(limit));b,pick,p,c=quota_cost(np.where(X,g,u),u,s,H);assert b==X.sum() and np.array_equal(X,pick);assert quota_cost(np.where(Y,g,l),u,s,H)[0]==b
        row=dict(**val,**r);rows.append(row);np.savez_compressed(savepath/f'{j}.npz',s=s,l=l,u=u,H=H,S=X,released=np.where(Y,g,np.nan),price=p,lower_cost=b);dump(savepath/f'{j}.json',hist);save(name,rows)
        print(j,r['primary'],r['previous_extra'],'->',r['global_lb'],r['global_ub'],'prices',r.get('primary_prices','-'),'sec',round(r['seconds'],2),round(time.perf_counter()-t0,2))
    print('completed',len(rows),sum(int(x['proved']) for x in rows))
if __name__=='__main__':
    if sys.argv[1]=='test':small()
    else:run_global(*sys.argv[1:])

def stress_global():
    rng=np.random.default_rng(126184);runs=trials=bad=cp_calls=0
    for n in range(4,12):
        sets=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);size=sets.sum(1)
        for rep in range(38):
            b=int(rng.integers(2,n));k=b-1;rows=int(rng.integers(2,7));real=rng.integers(0,15,(rows,n));a=real+rng.integers(0,13,(rows,n));base=top(real,k).sum(1);cap=base+((top(a,k).sum(1)-base)*rng.uniform(0,.8,rows)).astype(int);tr=top(real,k);M=((a-np.maximum(real,tr[:,:1]))>(cap-base)[:,None]).any(0)
            rk=int(rng.integers(1,8));r=rng.integers(0,18,(rk,n));order=np.sort(r,axis=1)[:,::-1];slack=rng.integers(0,9,rk);req=order[:,:b].sum(1)-slack;force=(r-order[:,b,None]>slack[:,None]);eligible=(order[:,b-1,None]-r<=slack[:,None]);F=force.all(0);diff=r-order[:,b-1,None];ext=np.clip(diff,-slack[:,None]-1,slack[:,None]+1);coeff=-ext;rhs=slack-np.maximum(ext,0).sum(1)
            s=rng.choice([-1,1],n);PR=(r,req,np.arange(rk),force,eligible,M,F,coeff,rhs);C=(a,real,cap,np.arange(rows)-rows//2,k,M|F);lb,Q,idx,T,info=initial(PR,C,b,s)
            primary=(size>=b)&((np.sort(np.where(sets[:,None,:],r,0),axis=-1)[:,:,-b:].sum(2)>=req).any(1));secondary=(np.sort(np.where(sets[:,None,:],real,a),axis=-1)[:,:,-k:].sum(2)<=cap).all(1);exact=int(size[primary&secondary].min());assert lb<=exact
            for fee in sorted(set([exact-1,exact,max(exact-2,b)])):
                if fee<b:continue
                ok,W,S,rec=global_feasible(PR,Q,idx,b,s,fee,T,time.perf_counter()+5);assert ok==(fee>=exact),(n,b,fee,ok,exact)
                if ok:assert W.sum()==fee and W[S].all() and S.sum()==b and sufficient(C,W) and ((r@S)>=req).any()
                cp_calls+=rec['cp'];trials+=1;bad+=int(not ok)
            runs+=1
    print('stress',runs,trials,cp_calls);assert cp_calls>0;dump('results/tables/public_global_stress.json',dict(status='PASS',instances=runs,decisions=trials,infeasible=bad,cp_calls=cp_calls))

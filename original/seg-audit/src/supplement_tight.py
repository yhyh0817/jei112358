"""Refine only unresolved extra-evidence costs, preserving old intervals."""
from supplement_strong import *
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import csr_matrix

def split_lower(C,idx,sign):
    a,r,B,p,k,need=C;n=len(sign);plus=idx[sign[idx]>0];minus=idx[sign[idx]<0];T=np.zeros((len(p),len(plus)+1),int)
    L=top(r,k)[:,0];U=top(a,k)[:,0]
    for j,(v,w,b,lo,hi) in enumerate(zip(a,r,B,L,U)):
        # Record minimum number on - required for each count on + at this price, optimizing over the kth threshold.
        theta=np.unique(np.r_[v,w]);theta=theta[(theta>=lo)&(theta<=hi),None];initial=np.maximum(v-theta,0);target=k*theta[:,0]+initial.sum(1)-b
        d=initial-np.maximum(w-theta,0);savings=lambda I:np.column_stack((np.zeros(len(d),int),np.sort(d[:,I],axis=-1)[:,::-1].cumsum(1)))
        P=savings(plus);M=savings(minus);Q=np.vstack([np.searchsorted(x,y) for x,y in zip(M,target[:,None]-P)]);T[j]=Q.min(0)
    envelope=T.max(0);best=int((envelope+np.arange(len(envelope)))[envelope<=len(minus)].min());return best,T

def extreme(v,w,k,perm):
    # Lovasz greedy linear extension of the top-k function over unrevealed slots.
    import bisect
    vals=sorted(v.tolist());lo=np.zeros(len(perm),np.int64);rank=len(v)-k
    for i in perm:
        if w[i]==v[i]:continue
        z=int(v[i]);y=int(w[i]);pos=bisect.bisect_left(vals,z);vals.pop(pos);t=vals[rank-1] if rank>0 else -1
        lo[i]=max(0,z-max(t,y));bisect.insort(vals,y)
    return lo

def test():
    rng=np.random.default_rng(48571);runs=valid=0
    for n in range(3,11):
        sets=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);sign=rng.permutation(np.where(np.arange(n)%2,1,-1));ix=np.arange(n)
        for rep in range(25):
            m=int(rng.integers(2,8));k=int(rng.integers(1,n+1));r=rng.integers(0,10,(m,n));a=r+rng.integers(0,12,(m,n));tr=top(r,k);gap=top(a,k).sum(1)-tr.sum(1);cap=tr.sum(1)+(gap*rng.uniform(.1,.9,m)).astype(int)
            C=(a,r,cap,np.arange(m),k,np.zeros(n,bool));best,T=split_lower(C,ix,sign)
            scores=np.sort(np.where(sets[:,None,:],r,a),axis=-1)[:,:,-k:].sum(2);nplus=sets[:,sign>0].sum(1);nminus=sets[:,sign<0].sum(1);assert (sets.sum(1)[(scores<=cap).all(1)]).min()>=best
            for j in range(m):
                order=rng.permutation(ix);coef=extreme(a[j],r[j],k,order);real=top(a,k).sum(1)[j]-scores[:,j];assert np.all(sets@coef>=real)
                assert np.array_equal(coef[order].cumsum(),real[np.left_shift(1,order).cumsum()]);valid+=len(sets)
                for t,val in enumerate(T[j]):assert val==nminus[(scores[:,j]<=cap[j])&(nplus==t)].min(initial=(sign<0).sum()+1)
            runs+=1
    res=dict(status='PASS',cases=runs,cut_checks=valid);print(res);dump('results/tables/supplement_tight_tests.json',res)

def real(family,ids):
    prev=read('supplement_strong_'+family);ref={int(x['task']):x for x in prev};ids=sorted(int(x) for x in ids)
    for j,(meta,g,l,u,s,H) in enumerate(make(family)):
        if j>max(ids):return
        if j not in ids:continue
        with np.load(ROOT/family/f'{j}.npz') as z:pkg={k:z[k] for k in z.files}
        S=pkg['S'];C=core(g,l,u,s,H,S,True);D,idx=reduce(C);start=time.perf_counter();lb,T=split_lower(D,idx,s);a,r,B,p,k,need=D;old=ref[j];m=int(need.sum());print(j,'split',lb+m,old['extra_lower'],old['extra_upper'],'nvar',len(idx),'seconds',time.perf_counter()-start)
        yield j,old,(g,l,u,s,H,S),pkg,D,idx,T,lb
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    if sys.argv[1]=='split':list(real(sys.argv[2],sys.argv[3:]))

def conditional(v,w,b,k,idx,groups,h):
    # For each feasible kth threshold, use the exact budget in each of two groups.
    lo=np.partition(w,len(w)-k)[-k];hi=np.partition(v,len(v)-k)[-k];theta=np.unique(np.r_[v,w]);theta=theta[(theta>=lo)&(theta<=hi),None]
    init=np.maximum(v-theta,0);target=k*theta[:,0]+init.sum(1)-b;d=init[:,idx]-np.maximum(w[idx]-theta,0);axes=np.zeros_like(d);sorts=[];slack=-target.copy()
    for I,q in zip(groups,h):
        if not len(I):continue
        z=d[:,I];sort=np.argsort(-z,axis=1,kind='stable');sorts.append(I[sort[:,:q]]);x=np.take_along_axis(z,sort,axis=1)
        slack+=x[:,:q].sum(1);axes[:,I]=z-x[:,min(q,len(I)-1),None]
    ok=slack>=0
    if not ok.any():return None
    result=np.concatenate(sorts,axis=1)[ok];d=axes[ok];slack=slack[ok];coeff=np.clip(d,-slack[:,None]-1,slack[:,None]+1)
    rhs=slack-np.maximum(0,coeff).sum(1);den=np.maximum(1,np.gcd.reduce(coeff,axis=1));M=np.column_stack((-coeff//den[:,None],rhs//den));M=np.unique(M,axis=0)
    return M,result[slack.argmax()]

def try_split(C,idx,sign,counts,deadline):
    a,r,cap,p,k,req=C;groups=[np.flatnonzero(sign[idx]==ss) for ss in (1,-1)];ip=IntegerProgram();ys=[ip.var(0,1)for i in idx];stats=dict(calls=0,nprice=0,balls=0,cp_time=0.);cand=req.copy()
    for ig,count in zip(groups,counts):
        ip.le([(ys[j],1) for j in ig],count);ip.le([(ys[j],-1) for j in ig],-count)
    diff=top(a,k).sum(1)-cap;used=np.zeros(len(p),bool);stash=[]
    while True:
        if time.perf_counter()>deadline:return None,None,stats
        if diff.max()<=0:return True,cand,stats
        assert not np.any(diff[used]>0)
        # One violated price of each sign. Pool high-quality group selections before integer search.
        batch=[int(diff.argmax())];other=np.flatnonzero((diff>0)&((p>0)!=(p[batch[0]]>0)))
        if len(other):batch.append(int(other[diff[other].argmax()]))
        for j in batch:
            used[j]=True;stats['nprice']+=1;pack=conditional(a[j],r[j],cap[j],k,idx,groups,counts)
            if pack is None:return False,None,stats
            M,proposal=pack;add_price(ip,ys,M);stats['balls']+=len(M);stash.append(proposal)
        if len(stash)<=8:
            for x in stash:
                for y in stash[-len(batch):]:
                    for first,second in ((x,y),(y,x)):
                        cand=req.copy();cand[idx[first[:counts[0]]]]=True;cand[idx[second[counts[0]:]]]=True
                        if sufficient(C,cand):return True,cand,stats
        remain=deadline-time.perf_counter()
        if remain<=0:return None,None,stats
        result=ip.solve(remain);stats['calls']+=1;stats['cp_time']+=result.wall_time
        if result.status==cp.INFEASIBLE:return False,None,stats
        if result.status==cp.MODEL_INVALID:raise ValueError(result.solution_info)
        if result.status==cp.UNKNOWN:return None,None,stats
        cand=req.copy();cand[idx]=np.asarray(result.solution[:len(ys)],bool);assert cand.sum()==req.sum()+sum(counts)
        diff=top(np.where(cand,r,a),k).sum(1)-cap

def decisions_test():
    rng=np.random.default_rng(478113);count=calls=0
    for n in range(4,12):
        sets=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool)
        for rep in range(35):
            m=int(rng.integers(2,10));k=int(rng.integers(1,n+1));r=rng.integers(0,9,(m,n));a=r+rng.integers(0,11,(m,n));tr=top(r,k);gap=top(a,k).sum(1)-tr.sum(1);cap=tr.sum(1)+(gap*rng.uniform(.25,.9,m)).astype(int)
            need=((a-np.maximum(r,tr[:,:1]))>(cap-tr.sum(1))[:,None]).any(0);C=a,r,cap,np.arange(m)-m//2,k,need;sign=rng.choice([-1,1],n)
            if sufficient(C,need):continue
            D,idx=reduce(C);feasible=(np.sort(np.where(sets[:,None,:],r,a),axis=2)[:,:,-k:].sum(2)<=cap).all(1)&sets[:,need].all(1);ok=sets[feasible];valid=np.zeros(n,bool);valid[idx]=True;valid[need]=True;ok=ok[~ok[:,~valid].any(1)]
            P=idx[sign[idx]>0];M=idx[sign[idx]<0];xx=ok[:,P].sum(1);yy=ok[:,M].sum(1)
            for l in range(len(P)+1):
                for h in range(len(M)+1):
                    x,X,st=try_split(D,idx,sign,[l,h],time.perf_counter()+5);assert x==np.any((xx==l)&(yy==h)),(l,h,xx,yy)
                    if x:assert X.sum()==need.sum()+l+h and sufficient(C,X)
                    count+=1;calls+=st['calls']
    record=dict(status='PASS',group_decisions=count,integer_calls=calls);print(record);dump('results/tables/supplement_split_tests.json',record)

def refine(family,seconds,ids):
    out=ROOT/(family+'_refined');out.mkdir(exist_ok=True)
    for j,old,(g,l,u,s,H,S),pkg,D,idx,T,lb in real(family,ids):
        start=time.perf_counter();deadline=start+float(seconds);m=int(D[-1].sum());lb=max(lb,int(old['extra_lower'])-m);ub=int(old['extra_upper'])-m;hist=[];env=T.max(0);pl=(s[idx]>0).sum();mi=len(idx)-pl
        with np.load(ROOT/(family+'_strong')/f'{j}.npz') as z:best=np.isfinite(z['released'])&~S
        strict=core(g,l,u,s,H,S,False);assert ub==best.sum()-m and sufficient(strict,best)
        while lb<ub:
            b=(lb+ub-1)//2;available=np.flatnonzero((env+np.arange(pl+1)<=b)&(b-np.arange(pl+1)<=mi));feasible=False
            for first in available:
                ts=time.perf_counter();x,X,st=try_split(D,idx,s,[int(first),int(b-first)],deadline);ev=dict(budget=b+m,first=first,ok=x,time=time.perf_counter()-ts,**st);hist.append(ev);print(j,ev)
                if x is None:feasible=None;break
                if x:
                    assert sufficient(strict,X) and X.sum()==b+m and not np.any(S&X)
                    best=X;ub=b;feasible=True;break
            if feasible is None:break
            if not feasible:lb=b+1
        pkg.update(released=np.where(best|S,g,np.nan),lower_cost=S.sum());np.savez_compressed(out/f'{j}.npz',**pkg);result=dict(task=j,lower=lb+m,upper=ub+m,closed=lb==ub,seconds=time.perf_counter()-start,history=hist);dump(out/f'{j}.json',result);print('end',j,lb+m,ub+m,result['seconds'])
if __name__=='__main__':
    if sys.argv[1]=='test_decisions':decisions_test()
    if sys.argv[1]=='refine':refine(sys.argv[2],sys.argv[3],sys.argv[4:])

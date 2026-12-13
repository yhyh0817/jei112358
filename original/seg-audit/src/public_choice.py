"""Counterfactual choice of primary evidence, for sensitivity only."""
from public_split import *
from public_two import mandatory

def choice(g,l,u,s,H,S):
    b=int(S.sum());M=np.zeros_like(S)
    if b>1:
        # Treat none as already revealed, still require that a proposed improvement fit within b-1 slots.
        k=b-1;p=np.unique(np.r_[g*s,l*s,u*s]);v=p[:,None]*s;init=np.maximum(0,u-v);r=init-np.maximum(0,g-v);a=init-np.maximum(0,l-v)
        tr=top(r,k);gap=init.sum(1)-tr.sum(1)-H;assert gap.min()>1.e-12
        M=np.any((a-np.maximum(r,tr[:,:1]))>=gap[:,None]-1e-12,axis=0)
    if b<2 or np.all(S[M]):return 0,M,S.copy()
    price=np.unique(np.r_[g*s,u*s]);v=price[:,None]*s;initial=np.maximum(0,u-v);r=initial-np.maximum(0,g-v);loss=initial.sum(1)
    ids=[np.flatnonzero(M),np.flatnonzero(~M)];rank=[group[np.argsort(-r[:,group],axis=1,kind='stable')]for group in ids];cost=[np.column_stack([np.zeros(len(price)),np.take_along_axis(r,q,axis=1).cumsum(1)]) for q in rank]
    current=int((M&S).sum())
    for m in range(min(b,len(ids[0])),current,-1):
        if b-m>len(ids[1]):continue
        remain=loss-cost[0][:,m]-cost[1][:,b-m];j=int(np.argmin(remain))
        if remain[j]<=H+1e-12:
            Y=np.zeros_like(S);Y[rank[0][j,:m]]=True;Y[rank[1][j,:b-m]]=True;assert Y.sum()==b and int((Y&M).sum())==m
            return int(M.sum()-m),M,Y
    return int(M.sum()-current),M,S.copy()

def test_choice():
    rng=np.random.default_rng(655127);trials=change=0
    for n in range(3,11):
        item=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);size=item.sum(1)
        for z in range(40):
            s=rng.permutation(np.where(np.arange(n)<=z%(n-1),1,-1));legal=item[(item@s)==0];g=rng.integers(-10,21,n)/16;l=g-rng.integers(0,16,n)/16;u=g+rng.integers(0,16,n)/16;H=(legal@g).max()+rng.random()*((legal@u).max()-(legal@g).max())+1/100000
            b,S,p,v=quota_cost(g,u,s,H);lb,M,Y=choice(g,l,u,s,H,S);check=np.zeros(n,bool);also=item[size==b-1]
            ok=item[size==b];opt=ok[(np.where(ok,g,u)@legal.T).max(1)<=H];assert len(opt)>0
            for i in range(n):
                x=g.copy();x[i]=l[i];check[i]=np.any((np.where(also,x,u)@legal.T).max(1)<=H)
            assert np.array_equal(check,M) and np.min((~opt&M).sum(1))==lb==int((~Y&M).sum()) and (np.all(opt==Y,axis=1)).any();change+=int((Y!=S).any());trials+=1
    d=dict(status='PASS',enumerations=trials,alternate=change);print(d);dump('results/tables/public_choice_tests.json',d)

def run_choice(family):
    ref={int(x['task']):x for x in read('supplement_split_'+family)};data=[];bank={};t=time.perf_counter()
    for j,(meta,g,l,u,s,H) in enumerate(make(family)):
        if j not in ref:continue
        if time.time()>datetime.datetime.fromisoformat(os.environ.get('RESEARCH_DEADLINE','2099-01-01T00:00:00+08:00')).timestamp():raise TimeoutError('deadline')
        row=ref[j]
        with np.load(ROOT/family/f'{j}.npz')as z:S=z['S']
        lb,M,Y=choice(g,l,u,s,H,S);assert (M&~S).sum()==int(row['mandatory']);changed=np.any(Y!=S)
        if changed:
            assert quota_cost(np.where(Y,g,u),u,s,H)[0]==Y.sum();r,T,hist,C=split_solve(g,l,u,s,H,Y,45);assert quota_cost(np.where(Y|T,g,l),u,s,H)[0]==Y.sum();bank[f'S_{j}']=Y;bank[f'T_{j}']=T
        else:r=row
        lower=int(row['extra_lower']);upper=int(row['extra_upper']);alt_lo=int(r['extra_lower']);alt_hi=int(r['extra_upper']);assert lb<=min(alt_lo,lower)
        data.append(dict(task=j,**meta,primary_cost=int(S.sum()),global_mandatory=int(M.sum()),primary_overlap=int((S&M).sum()),maximum_overlap=int((Y&M).sum()),any_primary_lower=lb,primary_lb=lower,primary_ub=upper,alternative_lb=alt_lo,alternative_ub=alt_hi,replaced=int(changed),global_closed=int(lb==min(alt_hi,upper)),fixed_proven_globally=int(upper==lb),better=int(alt_hi<lower),worse=int(alt_lo>upper)))
        if len(data)%25==0:print(family,len(data),sum(r['replaced'] for r in data),sum(r['global_closed']for r in data),round(time.perf_counter()-t,1))
    save('public_choice_'+family,data);np.savez_compressed('results/witnesses/public_two/'+family+'_choice.npz',**bank);print('end',len(data),{k:sum(r[k]for r in data)for k in ['replaced','global_closed','fixed_proven_globally','better','worse']})
if __name__=='__main__':
    for a in sys.argv[1:]:test_choice() if a=='test' else run_choice(a)

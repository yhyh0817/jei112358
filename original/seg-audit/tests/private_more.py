"""Independent integer lower bounds on disclosed counts, using the complete private table.
No solver or research modules. Only certifies an exclusion after exhaustive elimination.
See protocol/review_1212/independent_more.md. Never modifies the first independent checks.
"""
from pathlib import Path
from fractions import Fraction as F
import sys,csv,json,itertools,time,math
import numpy as np
from public_geometry import eye,ceil,floor,D
from private_extras import one_price
DROOT=Path('results/tables'); PK=Path('results/witnesses/public_two')
def tab(name):
    with (DROOT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def store(name,recs):
    (DROOT/(name+'.json')).write_text(json.dumps(recs,indent=2,default=lambda v:v.item()))
def from_counts(raw,tier,margin):
    n,d,_,_=raw.shape;values=[]
    for both in raw:
        a=[eye(tuple((h+z).tolist()),tuple(z.tolist()),int(z.sum()) if tier else -1,int(z[4:].sum()) if tier==2 else -1) for h,z in both]
        values.append([sum(q,F(0))/d for q in zip(*a)])
    gap=sum(q[0] for q in values);assert gap!=0
    truth=[(x-hi,x-y,x-lo) if gap>0 else (lo-x,y-x,hi-x) for x,lo,hi,y in values]
    assert all(l<=g<=u for l,g,u in truth);cut=abs(gap)+F(n*margin,1000)
    def ints(f):return np.array([[f(v) for v in t] for t in truth],np.int64).T
    return (ints(ceil),floor(cut)),(ints(floor),ceil(cut))

def largest(a,k):
    if k==0:return np.zeros(a.shape[:-1],np.int64)
    return np.partition(a,-k,axis=-1)[...,-k:].sum(-1)

def challenges(upper,s,k):
    (l,g,u),H=upper;t=np.unique(np.r_[0,s*l,s*g,s*u])[:,None]*s
    a0=np.maximum(0,u-t);A=a0-np.maximum(0,l-t);R=a0-np.maximum(0,g-t);B=a0.sum(1)-H-1
    # To prove that no smaller disclosure works, make the unknown gains as large as safely possible.
    assert (largest(R,k)<=B).all();pivot=np.partition(R,-k,axis=1)[:,-k];slack=B-largest(R,k)
    compulsory=(A-np.maximum(R,pivot[:,None])>slack[:,None]).any(0)
    return A,R,B,compulsory

def primaries(lower,s,b):
    (_,g,u),H=lower;t=np.unique(np.r_[s*g,s*u])[:,None]*s
    top=np.maximum(0,u-t);r=top-np.maximum(0,g-t);target=top.sum(1)-H;ok=largest(r,b)>=target
    assert ok.any();return r[ok],target[ok]

def needs_for_one(A,R,B,k,inc,exc,groups,counts):
    # theta is the actual kth-highest saving. Both endpoints attain knots, including ties.
    a=np.where(inc,R,A);r=np.where(exc,A,R)
    if largest(r,k)>B:return None
    if largest(a,k)<=B:
        take=inc.copy();leave=exc.copy()
        for q,h in zip(groups,counts):
            if h<0 or h>len(q):return None
            if h==0:leave[q]=1
            if h==len(q):take[q]=1
        return take,leave
    lo,hi=np.partition(r,-k)[-k],np.partition(a,-k)[-k]
    th=np.unique(np.r_[a,r]);th=th[(th>=lo)&(th<=hi)][:,None]
    v=np.maximum(0,a-th);gain=v-np.maximum(0,r-th);spare=B-v.sum(1)-k*th[:,0];saved=[]
    for q,h in zip(groups,counts):
        if h<0 or h>len(q):return None
        z=gain[:,q];v=-np.sort(-z,axis=1);spare+=v[:,:h].sum(1);saved.append((q,h,z,v))
    ok=spare>=0
    if not ok.any():return None
    take=inc.copy();leave=exc.copy();sl=spare[ok,None]
    for q,h,z,v in saved:
        if h==0:leave[q]=1
        elif h==len(q):take[q]=1
        else:
            take[q]=(z[ok]-v[ok,h,None]>sl).all(0)
            leave[q]=(v[ok,h-1,None]-z[ok]>sl).all(0)
    return take,leave

def primary_needs(P,T,b,inc,exc,groups,counts):
    # For a fixed primary price, maximize the b largest true savings among W.
    # Inserting/excluding i changes only the boundary of its own group, then the (b+1)-st overall.
    bag=[P[inc]];saved=[]
    for q,h in zip(groups,counts):
        if h<0 or h>len(q):return None
        v=-np.sort(-P[q]);bag.append(v[:h]);saved.append((q,h,v))
    ranked=-np.sort(-np.concatenate(bag));slack=ranked[:b].sum()-T
    if len(ranked)<b or slack<0:return None
    pivot=int(ranked[b]) if len(ranked)>b else 0;take=inc.copy();leave=exc.copy()
    for q,h,v in saved:
        if h==0:leave[q]=1
        elif h==len(q):take[q]=1
        else:
            take[q]=P[q]-max(pivot,v[h])>slack
            leave[q]=v[h-1]-np.maximum(P[q],pivot)>slack
    return take,leave

def propagate(A,R,B,k,s,inc,exc,total,primary=None,iterations=60):
    inc=inc.copy();exc=exc.copy();stats={'passes':0,'rows':0,'forced':0}
    for j in range(iterations):
        stats['passes']+=1
        if (inc&exc).any():return True,stats
        free=~(inc|exc);groups=[np.flatnonzero(free&(s==c))for c in (1,-1)]
        counts=[h-int(inc[s==c].sum())for h,c in zip(total,(1,-1))]
        if any(h<0 or h>len(q) for q,h in zip(groups,counts)):return True,stats
        take=inc.copy();leave=exc.copy()
        if primary is not None:
            ans=primary_needs(*primary,k+1,inc,exc,groups,counts)
            if ans is None:return True,stats
            take|=ans[0];leave|=ans[1]
        gap=largest(np.where(inc,R,A),k)-B
        for i in np.argsort(-gap,kind='stable'):
            if gap[i]<=0:break
            ans=needs_for_one(A[i],R[i],B[i],k,inc,exc,groups,counts);stats['rows']+=1
            if ans is None:return True,stats
            take|=ans[0];leave|=ans[1]
            if (take&leave).any():return True,stats
            if any(take[s==c].sum()>h or (~leave[s==c]).sum()<h for h,c in zip(total,(1,-1))):return True,stats
        dif=int(((take|leave)&free).sum());stats['forced']+=dif
        if dif==0:break
        inc,exc=take,leave
    return False,stats

def remaining(A,R,B,k,s,inc,m):
    groups=[np.flatnonzero((s==c)&~inc)for c in (1,-1)];h=m-int(inc.sum())
    req=np.array([(a,h-a)for a in range(max(0,h-len(groups[1])),min(h,len(groups[0]))+1)],int)
    if not len(req):return []
    tmp=np.where(inc,R,A);gaps=largest(tmp,k)-B
    for i in np.argsort(-gaps,kind='stable'):
        if gaps[i]<=0:break
        req=req[one_price(tmp[i],R[i],groups,req,k,B[i])]
        if not len(req):break
    return [tuple(h+int(inc[s==c].sum())for h,c in zip(r,(1,-1)))for r in req]

def fixed(family):
    old=json.loads((DROOT/f'supplement_independent_{family}_split.json').read_text());out=[]
    rows={int(x['task']):x for x in tab('supplement_split_'+family)}
    with np.load('cache/public_hist_'+family+'.npz')as hist:
        for r in old['records']:
            if r['ok']:continue
            j=r['task'];row=rows[j];start=time.perf_counter()
            with np.load(PK/(family+'_split')/f'{j}.npz')as z:s=z['s'];S=z['S'];m=np.isfinite(z['released']).sum()-1
            assert m==S.sum()+int(row['extra_upper'])-1;k=int(S.sum())-1
            upper,_=from_counts(hist[row['idx']],['none','area','area_overlap'].index(row['tier']),int(round(float(row['margin'])*1000)))
            A,R,B,M=challenges(upper,s,k);inc=S|M;left=remaining(A,R,B,k,s,inc,m);info=[]
            for h in left:
                ok,stat=propagate(A,R,B,k,s,inc,np.zeros_like(S),h);info.append(dict(total=h,excluded=ok,**stat))
            rec=dict(task=j,extra=m+1-S.sum(),ok=all(v['excluded'] for v in info),splits=info,elapsed=time.perf_counter()-start);out.append(rec);print(rec)
    store('private_more_'+family,dict(earlier=old['proved'],total=old['checked'],proved=old['proved']+sum(v['ok']for v in out),records=out))

def primary_options(P,T,b,s,inc,m):
    # Every primary witness admits an endpoint price. At such a price a best completion takes
    # the m-|inc| highest unused weights. A mandatory item may belong to W without belonging to S.
    t=m-int(inc.sum())
    if t<0 or m<b:return np.empty(0,int)
    pool=np.column_stack((P[:,inc],-np.sort(-P[:,~inc],axis=1)[:,:t]))
    return np.flatnonzero(largest(pool,b)>=T)

def joint_exclude(C,P,T,b,s,m,seconds=6):
    A,R,B,M=C;n=len(s);k=b-1;end=time.perf_counter()+seconds
    rec=dict(prices=len(T),mandatory=int(M.sum()),after_overlap=0,after_common=0,groups=0,tries=0,unresolved=0,expired=False)
    if m<b or m<M.sum():return True,rec
    assert b<n and m<n
    ids=primary_options(P,T,b,s,M,m);rec['after_overlap']=len(ids)
    if len(ids)==0:return True,rec
    P=P[ids];T=T[ids];slack=largest(P,b)-T;boundary=np.partition(P,-b-1,axis=1)[:,-b-1];forced=P-boundary[:,None]>slack[:,None]
    F=forced.all(0)|M;ids=primary_options(P,T,b,s,F,m);rec['after_common']=len(ids)
    if len(ids)==0:return True,rec
    splits=remaining(A,R,B,k,s,F,m)
    if not splits:return True,rec
    parts={}
    for i in ids:
        combined=forced[i]|F;parts.setdefault(combined.tobytes(),(combined,[]))[1].append(i)
    rec['groups']=len(parts)
    exc=np.zeros(n,bool)
    for inc,ix in parts.values():
        if time.perf_counter()>end:rec['expired']=True;return False,rec
        valid=primary_options(P[ix],T[ix],b,s,inc,m)
        if not len(valid):continue
        groups=[np.flatnonzero((s==c)&~inc)for c in (1,-1)]
        # Test a cheap common necessary condition before enumerating individual rows.
        for total in splits:
            counts=[h-int(inc[s==c].sum()) for c,h in zip((1,-1),total)]
            if any(h<0 or h>len(q)for h,q in zip(counts,groups)):continue
            for h in valid:
                if time.perf_counter()>end:rec['expired']=True;return False,rec
                j=ix[h];prim=(P[j],T[j]);ans=primary_needs(*prim,b,inc,exc,groups,counts)
                if ans is None:continue
                rec['tries']+=1;ok,stat=propagate(A,R,B,k,s,*ans,total,primary=prim)
                if not ok:rec['unresolved']+=1;return False,rec
    return True,rec

def joint(family,timeout,only=None):
    name='independent_joint_'+family;rows=tab('public_final_'+family);stats=[];t0=time.perf_counter()
    with np.load('cache/public_hist_'+family+'.npz')as hist:
        for row in rows:
            j=int(row['task']);t=time.perf_counter()
            if only and j not in only:continue
            with np.load(PK/(family+'_final')/f'{j}.npz')as z:s=z['s'];S=z['S'];m=int(np.isfinite(z['released']).sum())-1
            b=int(S.sum());assert b==int(row['primary']) and m==int(row['final_total'])-1
            if m<b:ok=True;info={'method':'size'}
            else:
                assert 1<b<len(s)
                upper,lower=from_counts(hist[row['idx']],['none','area','area_overlap'].index(row['tier']),int(round(float(row['margin'])*1000)))
                C=challenges(upper,s,b-1);P,T=primaries(lower,s,b);ok,info=joint_exclude(C,P,T,b,s,m,seconds=timeout)
                if info['after_overlap']==0:info['method']='overlap'
                elif info['after_common']==0:info['method']='common'
                elif info['tries']==0:info['method']='split'
                else:info['method']='propagation'
            rec=dict(task=j,ok=ok,primary=b,total=m+1,seconds=time.perf_counter()-t,**info);stats.append(rec)
            if not ok or info.get('tries') or len(stats)%15==0:print(family,rec)
    summary=dict(checked=len(stats),proved=sum(r['ok']for r in stats),seconds=time.perf_counter()-t0);print(summary)
    store(name+('_targeted' if only else ''),dict(**summary,records=stats))

def test():
    rng=np.random.default_rng(1287345);ncase=hits=feasible=checked=0
    for n in range(4,12):
        sets=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(bool);sz=sets.sum(1)
        for i in range(64):
            b=int(rng.integers(2,n));k=b-1;s=rng.choice([1,-1],n);s[0]=1;s[1]=-1
            m=int(rng.integers(b,n));W=sets[rng.choice(np.flatnonzero(sz==m))];inc=W&(rng.random(n)<.3);exc=~W&(rng.random(n)<.3)
            total=[W[s==j].sum()for j in (1,-1)];g=[np.flatnonzero(~(inc|exc)&(s==c))for c in (1,-1)];counts=[(W[q]).sum()for q in g]
            valid=(sz==m)&(sets[:,s==1].sum(1)==total[0])&sets[:,inc].all(1)&~sets[:,exc].any(1);opts=sets[valid];assert len(opts)
            R=rng.integers(0,10,(5,n));A=R+rng.integers(0,12,(5,n));V=largest(np.where(sets[:,None,:],R,A),k)
            B=largest(R,k)+((largest(A,k)-largest(R,k))*rng.uniform(.05,1.,5)).astype(int)
            if i%3==1:B=np.maximum(B,largest(np.where(W,R,A),k))
            P=rng.integers(0,25,(4,n));T=largest(P,b)-rng.integers(0,20,4);L=largest(np.where(sets[:,None,:],P,0),b);elig=(V<=B).all(1);pr=(L>=T)
            for j in range(5):
                possible=opts[V[valid,j]<=B[j]];ans=needs_for_one(A[j],R[j],B[j],k,inc,exc,g,counts)
                assert (ans is None)==(len(possible)==0)
                if len(possible):assert np.array_equal(ans[0],possible.all(0)) and np.array_equal(ans[1],~possible.any(0))
                checked+=1
            for j in range(4):
                possible=opts[pr[valid,j]];ans=primary_needs(P[j],T[j],b,inc,exc,g,counts)
                assert (ans is None)==(len(possible)==0)
                if len(possible):assert np.array_equal(ans[0],possible.all(0)) and np.array_equal(ans[1],~possible.any(0))
                checked+=1
            ok,_=propagate(A,R,B,k,s,inc,exc,total,(P[0],T[0]));assert not ok or not (elig&valid&pr[:,0]).any()
            q=np.partition(R,-k,axis=1)[:,-k];M=(A-np.maximum(R,q[:,None])>(B-largest(R,k))[:,None]).any(0)
            assert sets[elig][:,M].all();available=(sz==m)&pr.any(1)&elig
            ok,info=joint_exclude((A,R,B,M),P,T,b,s,m);assert not ok or not available.any(),(info,n,i)
            assert set(primary_options(P,T,b,s,inc,m))==set(np.flatnonzero(pr[(sz==m)&sets[:,inc].all(1)].any(0)))
            ncase+=1;hits+=ok;feasible+=int(available.any())
    summary=dict(status='PASS',cases=ncase,local_decisions=checked,feasible=feasible,exclusions=hits,not_closed=ncase-feasible-hits);print(summary);store('private_more_tests',summary)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='fixed':fixed(sys.argv[2])
    elif sys.argv[1]=='joint':joint(sys.argv[2],float(sys.argv[3]),list(map(int,sys.argv[4:])))


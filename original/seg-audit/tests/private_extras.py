"""Internal cost verifier, from complete pixel counts; no call to a solver or research code.
Does not replace public_geometry.py. The latter needs only one partially revealed packet.
"""
import itertools,math,csv,sys,time,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from public_geometry import eye,ceil,floor,D
ROOT=Path('results/witnesses/public_two')

def from_hist(raw,level,margin):
    n,d,_,_=raw.shape;terms=[]
    for row in raw:
        v=[]
        for y,z in row:
            v.append(eye(tuple(map(int,z+y)),tuple(map(int,z)),int(z.sum()) if level>=1 else -1,int(z[4:].sum()) if level>=2 else -1))
        terms.append(tuple(sum(x,F(0))/d for x in zip(*v)))
    total=sum(x[0] for x in terms);H=floor(abs(total)+n*F(margin,1000));assert total!=0
    calc=lambda x,a,b,c:(x-b,x-c,x-a) if total>0 else (a-x,c-x,b-x)
    return np.array([[ceil(v)for v in calc(*q)]for q in terms],np.int64).T,H

def sum_max(x,k):return np.sort(x,axis=-1)[...,-k:].sum(-1)

def one_price(a,r,quota,req,k,B):
    # Return achievable split counts. Enumerate integer thresholds by the full union of possible values.
    # A nonempty reduction must satisfy min_theta[k*theta+sum(max(saving-theta,0))] <= B.
    n=len(a);u=np.sort(a)[-k];l=np.sort(r)[-k];theta=np.unique(np.r_[a,r]);theta=theta[(theta<=u)&(theta>=l)][:,None];v=np.maximum(0,a-theta);target=k*theta[:,0]+v.sum(1)-B
    vals=v-np.maximum(0,r-theta);total=np.zeros((len(theta),len(req)),np.int64)
    for q,counts in zip(quota,req.T):
        sortedvals=-np.sort(-vals[:,q],axis=1);sums=np.column_stack([np.zeros(len(theta),np.int64),np.cumsum(sortedvals,axis=1)])
        total+=sums[:,counts]
    return (total>=target[:,None]).any(0)

def certify(l,g,u,H,s,S,fee):
    b=int(S.sum());k=b-1;n=len(s);assert np.all(l<=g) and np.all(g<=u)
    stats=dict(required=0,prices=0,remaining_splits=0,enumerated=0)
    if fee==0:return dict(**stats,ok=True)
    assert k>=1 and fee<=n-b
    # A finite price is a witness. No assumption about adequacy of the collection is needed for a lower bound.
    prices=np.unique(np.r_[0,l*s,g*s,u*s]);t=prices[:,None]*s;m=np.maximum(0,u-t);cap=m.sum(1)-H-1;real=m-np.maximum(0,g-t);optim=m-np.maximum(0,np.where(S,g,l)-t);tr=np.sort(real,axis=1)[:,-k:];residual=cap-tr.sum(1);assert residual.min()>=0
    forced=(((optim-np.maximum(tr[:,:1],real))>residual[:,None]).any(0));stats['required']=int(forced.sum());assert not np.any(S&forced) and forced.sum()<=fee
    h=fee-1-int(forced.sum())
    if h<0:return dict(**stats,ok=True)
    optim[:,forced]=real[:,forced];gaps=sum_max(optim,k)-cap;order=np.argsort(-gaps,kind='stable');q=[np.flatnonzero((s==z)&~(forced|S)) for z in (1,-1)]
    req=np.array([(i,h-i) for i in range(h+1) if i<=len(q[0]) and h-i<=len(q[1])],int);assert len(req)
    for j in order:
        if gaps[j]<=0:break
        req=req[one_price(optim[j],real[j],q,req,k,cap[j])];stats['prices']+=1
        if not len(req):return dict(**stats,ok=True)
    stats['remaining_splits']=len(req)
    # Any remaining small class is checked by literal subsets. Retain an unresolved status beyond this verifier's scope.
    total_combs=sum(math.comb(len(q[0]),i)*math.comb(len(q[1]),j) for i,j in req)
    if total_combs>200000:return dict(**stats,ok=False)
    for i,j in req:
        its=(x+y for x in itertools.combinations(q[0],i) for y in itertools.combinations(q[1],j))
        while True:
            chunk=list(itertools.islice(its,512))
            if not chunk:break
            stats['enumerated']+=len(chunk);x=np.zeros((len(chunk),n),bool)
            if h:x[np.arange(len(chunk))[:,None],np.array(chunk)]=True
            for a in order:
                if gaps[a]<=0 or not len(x):break
                x=x[sum_max(np.where(x,real[a],optim[a]),k)<=cap[a]]
            if len(x):return dict(**stats,ok=False)
    return dict(**stats,ok=True)

def run(family,tag):
    d=Path('results/tables');meta=list(csv.DictReader(open(d/f'supplement_{tag}_{family}.csv',encoding='utf-8')));z=dict(np.load(f'cache/public_hist_{family}.npz'));out=[];t=time.perf_counter()
    for row in meta:
        j=int(row['task']);raw=z[row['idx']];pack=ROOT/(family+'_'+tag)/f'{j}.npz'
        with np.load(pack) as b:s=b['s'];S=b['S'];known=np.isfinite(b['released']);assert np.array_equal(1-2*np.random.default_rng(int(row['seed'])).permutation(np.arange(len(s))%2),s)
        fee=int(known.sum()-S.sum());assert fee==int(row['extra_upper'])
        v,H=from_hist(raw,['none','area','area_overlap'].index(row['tier']),int(round(float(row['margin'])*1000)));rec=certify(*v,H,s,S,fee);out.append(dict(task=j,extra=fee,**rec))
        if len(out)%20==0 or not rec['ok']:print(j,rec,round(time.perf_counter()-t,3))
    summary=dict(checked=len(out),proved=sum(x['ok']for x in out),enumerated=sum(x['enumerated'] for x in out),seconds=time.perf_counter()-t);print(summary);(d/f'supplement_independent_{family}_{tag}.json').write_text(json.dumps(dict(**summary,records=out),indent=2))
if __name__=='__main__':run(*sys.argv[1:])

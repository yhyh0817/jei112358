"""Exact two-reader comparison. Locked rows follow DeployRank Thm 4 (one stratum).
Finite releases remain eligible. No probability model or oracle access in replay.
"""
import sys,itertools,time,math
from pathlib import Path
import numpy as np
from common import save,read,dump
from certificate import proof_frontier,exchange,loss_fast
from online import pap_panels,riga_panels,nominal,TIERS
ROOT=Path('results/witnesses/public_two'); ROOT.mkdir(exist_ok=True,parents=True)
EPS=2e-10

def locked(u,s,H):
    # Reveal a prefix on each side. Suffix gains follow E(i,j)=positive(a[i]+b[j])+E(i+1,j+1).
    a,b=[np.sort(u[s==side])[::-1] for side in (1,-1)]
    v=np.zeros((len(a)+1,len(b)+1))
    for i in range(len(a)-1,-1,-1):v[i,:-1]=np.maximum(0.,a[i]+b)+v[i+1,1:]
    m,n=np.where(v<=H+1e-12); return int((m+n).min())

def quota_cost(x,u,s,H):
    y,t,order=proof_frontier(x,u,s);feas=np.flatnonzero(y<=H+1e-12)
    if not len(feas):return len(s)+1,None,None,None
    k=int(feas[0]);S=np.zeros(len(s),bool);S[order[k,:k]]=1
    assert abs(exchange(np.where(S,x,u),s)-y[k])<1e-8
    return k,S,float(t[k]),float(y[k])

def mandatory(g,l,u,s,H,S):
    # For every j, find best k=(b-1) truth-reveals if only j could take its optimistic low value.
    # Single insertion into top k. Includes price knots newly introduced by *every* l_j.
    k=int(S.sum())-1;out=np.zeros(len(g),bool)
    if k<=0:return out
    p=np.unique(np.r_[s*g,s*l,s*u]);v=p[:,None]*s
    a=np.maximum(u-v,0);r=a-np.maximum(g-v,0);alt=a-np.maximum(l-v,0)
    part=np.partition(r,len(g)-k,axis=1)[:,-k:];base=a.sum(1)-part.sum(1)
    assert base.min()>H+1e-12,(base.min(),H,k)
    extra=np.maximum(0.,alt-np.maximum(r,part[:,:1]));best=np.min(base[:,None]-extra,axis=0)
    out[~S]=best[~S]<=H+1e-12;return out

def check_one(g,l,u,s,H):
    b,S,p,c=quota_cost(g,u,s,H);assert b<=len(g)
    lock=locked(u,s,H);assert lock<=b
    lb,_,_,_=quota_cost(np.where(S,g,l),u,s,H);ub,_,_,_=quota_cost(np.where(S,g,u),u,s,H);assert lb<=b==ub
    req=mandatory(g,l,u,s,H,S);lo2=quota_cost(np.where(S|req,g,l),u,s,H)[0]
    assert lb<=lo2<=b and (not req.any() or lb<b)
    return dict(n=len(s),locked=lock,cost=b,public_min=lb,public_max=ub,mandatory=int(req.sum()),after_mandatory=lo2,closed=int(lo2==b),price=p,slack=H-c),S,req

def enum_test():
    rng=np.random.default_rng(1510537);trials=comp=assignments=0
    for n in range(2,10):
        bits=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);cnt=bits.sum(1)
        for repeat in range(16):
            s=rng.permutation(np.where(np.arange(n)<=repeat%(n-1),1,-1));legal=bits[bits@s==0];assignments+=len(legal)
            g=rng.integers(-8,9,n)/8;l=g-rng.integers(0,8,n)/8;u=g+rng.integers(0,8,n)/8
            low=(legal@g).max();high=(legal@u).max();H=low+(high-low)*rng.random()+1/65536
            def brute(x):
                arr=np.where(bits,x,u);ok=(arr@legal.T).max(1)<=H;return cnt[ok].min()
            r,S,req=check_one(g,l,u,s,H);maskok=~(bits.astype(int)@legal.astype(int).T>0)
            lock=cnt[np.where(maskok,(legal@u)[None,:],-np.inf).max(1)<=H].min();assert lock==r['locked']
            b=brute(g);assert b==r['cost'];assert brute(np.where(S,g,l))==r['public_min'];assert brute(np.where(S,g,u))==b
            for j in np.flatnonzero(~S):
                x=g.copy();x[j]=l[j];assert (brute(x)<b)==req[j];comp+=1
            trials+=1
    res=dict(status='PASS',trials=trials,assignment_lists_total=assignments,one_hidden_tests=comp);print(res);dump('results/tables/public_two_tests.json',res)

def tasks(family='pilot'):
    if family=='pilot':
        seen=set()
        for key,d,m,I in itertools.chain(pap_panels(),riga_panels()):
            k=(key['site'],key['target'])
            if key['dataset']=='riga' and k in seen: continue
            seen.add(k);yield key,d,I,20261212
    elif family=='transfer':
        from transfer_counts import panels
        yield from panels()
    elif family=='ima':
        from ima_eval import pair_panels
        z=dict(np.load('results/scores/ima.npz'))
        for key,d,m,I,ids,refs in pair_panels(z):yield key,d,I,20261212

def make(family='pilot'):
    for index,(key,d,I,seed) in enumerate(tasks(family)):
        n=len(d);i=np.arange(n);nom=nominal(n,seed);s=1-2*nom;v=d[i,nom];sign=1 if v.sum()>=0 else -1;x=v*sign;g=x-d[i,1-nom]*sign;T=x.sum();q=int(sign==1);L=exchange(g,s)
        for j,tier in enumerate(TIERS):
            l=x-sign*I[j,q,i,nom];u=x-sign*I[j,1-q,i,nom];assert (l<=g+1e-11).all() and (u>=g-1e-11).all();l=np.minimum(l,g);u=np.maximum(u,g)
            for m in (0.,.001,.02):
                H=T+n*m
                yield dict(**key,idx=index,seed=seed,margin=m,tier=tier,total=T,opposite=(L-T)/n,H=H,n=n,flip=int(L>H+1e-12),tie=int(T<=n*1e-10)),g,l,u,s,H

def retest():
    records=read('pap_retention');gates=[]
    for key in read('pap_retention_min'):
        if int(key['oracle_min'])==0:continue
        rows=[r for r in records if all(r[x]==key[x] for x in ('target','a','b')) and int(r['retained']) in (24,48,98)];assert len(rows)==3
        hit=[r['retained'] for r in rows if int(r['oracle_stable']) and float(r['random_stable'])<.5];gates.append(dict(**key,passes=int(bool(hit)),budgets='|'.join(hit)))
    save('pap_gate_d',gates)
    for label in ['disc','cup']:
        sub=[x for x in gates if x['target']==label];print('D',label,sum(x['passes'] for x in sub),len(sub))
    tr=read('pap_retention_transfer')
    for kind in sorted(set(x['evaluated_on'] for x in tr)):
        ar=np.array([float(x['transferred'])/float(x['random_median']) for x in tr if x['evaluated_on']==kind]);print(kind,len(ar),sum(ar<1-1e-9),round(np.median(1-ar),4))

def run(family):
    data=[];t=time.perf_counter();out=ROOT/family;out.mkdir(exist_ok=True)
    for j,(m,g,l,u,s,H) in enumerate(make(family)):
        row=dict(task=j,**m)
        if not (m['flip'] or m['tie']):
            r,S,req=check_one(g,l,u,s,H);row.update(r);np.savez_compressed(out/f'{j}.npz',s=s,l=l,u=u,H=H,S=S,released=np.where(S,g,np.nan),price=r['price'],lower_cost=r['public_min'])
        data.append(row)
        if j%36==35:print('tested',j+1,round(time.perf_counter()-t,2))
    save('public_two_'+family,data)
    for dataset in sorted(set(x['dataset'] for x in data)):
        for tier in TIERS:
            a=[x for x in data if x['dataset']==dataset and x['tier']==tier];b=[x for x in a if 'cost' in x];print(dataset,tier,'exclusion',len(b),'/',len(a),'strict',sum(x['locked']<x['cost'] for x in b),'saves10',sum(0<x['cost']<=.9*x['n'] for x in b),'gap',sum(x['public_min']<x['cost'] for x in b),'closed',sum(x['closed'] for x in b))
if __name__=='__main__':
    for v in sys.argv[1:]:
        if v=='test':enum_test()
        elif v=='retention':retest()
        else:run(v)

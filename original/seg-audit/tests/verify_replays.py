"""Replay paid prefixes, exact ties, workload conservation and no peeking. No optimizer calls."""
import numpy as np,itertools,time,sys,collections
from common import dump,read
from online import POLICIES,MARGINS,TIERS,pap_panels,riga_panels,adverse_order

def opt(d,s):
    a=np.sort(d[s>0])[::-1];b=np.sort(d[s<0])[::-1];k=min(len(a),len(b));return np.sum(np.maximum(0.,a[:k]+b[:k]))

def decide(g,u,l,s,seen,T,sign):
    lo=opt(np.where(seen,g,l),s) if sign else opt(g[seen],s[seen]);hi=opt(np.where(seen,g,u),s)
    assert lo<=hi+1e-10
    return 1 if lo>T else (-1 if hi<=T else 0)

def policy_replay(g,u,s,tie,route,last):
    # Reconstruct each next index independently using only the observed prefix and public pessimistic bounds.
    values=u.copy();unknown=np.ones(len(s),bool);pos=np.flatnonzero(s>0);neg=np.flatnonzero(s<0);m=min(len(pos),len(neg))
    for step,r in enumerate(route[:last]):
        a=pos[np.lexsort((tie[pos],-values[pos]))[:m]];b=neg[np.lexsort((tie[neg],-values[neg]))[:m]];legal=(values[a]+values[b]>0)&(unknown[a]|unknown[b]);ix=int(np.argmax(legal));assert legal[ix]
        candidates=[h for h in (a[ix],b[ix]) if unknown[h]];chosen=max(candidates,key=lambda j:(values[j],-tie[j]));assert r==chosen,(step,r,chosen)
        values[r]=g[r];unknown[r]=False

def panels(family):
    if family=='probe':
        from probe_eval import panels as extra_panels
        yield from extra_panels()
    if family=='pap':yield from pap_panels()
    if family=='riga':yield from riga_panels()
    if family=='ima':
        from ima_eval import pair_panels,SCORE
        for group in pair_panels(dict(np.load(SCORE))):yield group[:4]

def main(family):
    t0=time.perf_counter();rows=read(family+'_queries');archive=np.load(f'results/witnesses/{family}_queries.npz');policies=archive['policies'].tolist();assert policies==list(POLICIES) and archive['tiers'].tolist()==list(TIERS)
    pool={};count=signed=routes=walk=cert=costmatch=0
    def group(r):return tuple(str(r.get(k,''))for k in ('dataset','site','target','a','b','refs'))
    for key,d,proxy,inter in panels(family):pool[group(key)]=(d,proxy,inter)
    for case,subset in itertools.groupby(rows,key=lambda r:r['case']):
        part=list(subset);assert len(part)==6;row=part[0];seed=int(row['seed']);d,proxy,inter=pool[group(row)];n=len(d);ids=np.arange(n);nom=np.random.default_rng(seed).permutation(ids%2);s=1-2*nom;sg=int(row['direction']);x=sg*d[ids,nom];total=x.sum();assert total>0 and abs(total/n-float(row['nominal']))<1e-11
        g=sg*(d[ids,nom]-d[ids,1-nom]);tie=np.random.default_rng(879317+seed).permutation(n);orders=archive[case+'_orders'];proofs=np.unpackbits(archive[case+'_proofs'],axis=-1,count=n).astype(bool);assert np.all(np.sort(orders,axis=-1)==ids);count+=1
        for m,tier in enumerate(TIERS):
            l=x-sg*inter[m,int(sg>0),ids,nom];u=x-sg*inter[m,int(sg<0),ids,nom];assert np.all(l<=g+1e-10) and np.all(g<=u+1e-10)
            route=orders[m,policies.index('active_quota')];last=max(int(r['active_quota']) for r in part if r['tier']==tier);policy_replay(g,u,s,tie,route,last);routes+=last
            rank=lambda f:np.lexsort((tie,-f));expected=[np.argsort(tie),rank(proxy),rank(abs(x)),rank(u),rank(x)];assert np.array_equal(orders[m,:5],np.stack(expected))
            a,b=[ix[np.lexsort((tie[ix],-u[ix]))] for ix in [np.flatnonzero(s>0),np.flatnonzero(s<0)]];p=min(len(a),len(b));o=np.array([j for k in range(p) for j in sorted((a[k],b[k]),key=lambda r:-u[r])]+a[p:].tolist()+b[p:].tolist());assert np.array_equal(o,orders[m,5])
            for h,margin in enumerate(MARGINS):
                r=part[2*m+h];assert r['tier']==tier and float(r['margin'])==margin and group(r)==group(row);T=total+n*(margin+1.e-10);truth=1 if opt(g,s)>T else -1;assert (truth==1)==bool(int(r['flip']));A,B,X=proofs[2*m+h];assert int(r['strict_min'])==sum(A) and int(r['sign_min'])==sum(B)
                if truth==1:
                    assert s[A].sum()==0 and g[A].sum()>T and np.all(B<=X) and s[X].sum()==0 and np.where(B,g,l)[X].sum()>T
                    # Independently check no cheaper explicit reversal by maximizing with one fewer swap each way.
                    k=int(A.sum()//2);prev=sum(np.sort(g[s==side])[::-1][:k-1].sum() for side in [1,-1]);assert prev<=T
                else:
                    assert np.array_equal(A,B) and not X.any() and opt(np.where(A,g,u),s)<=T+1.e-11
                cert+=2
                for j,p in enumerate(policies):
                    rankpos=np.empty(n,int);rankpos[orders[m,j]]=ids
                    for sign in (True,False):
                        field=('sign_'if sign else '')+p
                        if field not in r:continue
                        k=int(r[field]);assert k>=(B if sign else A).sum()
                        assert decide(g,u,l,s,rankpos<k,T,sign)==truth
                        if k:assert decide(g,u,l,s,rankpos<k-1,T,sign)==0
                        walk+=1;signed+=int(sign)
        if count%200==0:print(family,'replayed',count,'prefixes',walk,round(time.perf_counter()-t0,1))
    result=dict(status='PASS',cases=count,rows=len(rows),certificates=cert,first_decisions=walk,sign_decisions=signed,adaptive_steps_from_visible_data=routes,seconds=time.perf_counter()-t0);print(result);dump('results/tables/'+family+'_online_replay.json',result)
if __name__=='__main__':main(sys.argv[1])

"""Independent replay of all joint and spatial decisions, including total byte arithmetic."""
from pathlib import Path
import numpy as np,itertools,time,sys
from common import read,dump,save
from verify_replays import policy_replay,opt,decide
from spatial_replay import tasks,POLICY,MARGINS,STORAGE

def no_cheaper_upper(g,u,s,ct,T):
    # At b=ct-1, every fixed reveal-set loss is minimized at one of these finitely many kinks.
    if not ct:return True
    p=np.unique(np.r_[s*u,s*g]);a=np.maximum(0,u-s*p[:,None]);b=np.maximum(0,g-s*p[:,None]);cost=a.sum(axis=1);m=ct-1
    if m:cost-=np.partition(a-b,len(g)-m,axis=1)[:,-m:].sum(axis=1)
    return np.min(cost)>T-2.e-11

def check_joint(family):
    from joint_audit import data
    entries={tag:(v,inter,names)for tag,v,inter,names in data(family)};w=dict(np.load('results/witnesses/'+family+'_joint.npz'));pairs=list(itertools.combinations(range(4),2));nexp=nexc=singles=tally=0
    for r in read(family+'_joint'):
        k=r['case'];X,inter,names=entries[r['panel']];n=len(X);I=np.arange(n);o=w[k+'_nom'];paid=w[k+'_paid'];s=1-2*o;assert np.array_equal(o,np.random.default_rng(int(r['seed'])).permutation(I%2));assert paid.sum()==int(r['upper'])>=int(r['lower']);win=names.index(r['leader']);sel=X[I,o];assert win==sel.mean(0).argmax();fee=[];j=0
        for model in range(4):
            if model==win:continue
            a,b=sorted([win,model]);d=X[:,:,win]-X[:,:,model];x=d[I,o];g=x-d[I,1-o];T=x.sum()+n*(float(r['margin'])+1.e-10);sign=1 if win==a else -1;idx=pairs.index((a,b));u=x-sign*inter[idx,2*int(r['tier']=='area_overlap'),int(sign<0),I,o];assert (u>=g-1e-10).all()
            if r['kind']=='explicit':
                K=min((s>0).sum(),(s<0).sum());curve=np.cumsum(np.sort(g[s>0])[::-1][:K]+np.sort(g[s<0])[::-1][:K]);feas=np.where(curve>T)[0]
                if len(feas):fee.append(2*(int(feas[0])+1))
                if names[model]==r['challenger']:assert s[paid].sum()==0 and g[paid].sum()>T
            else:
                single=w[k+'_individual'][j];assert opt(np.where(single,g,u),s)<=T+1.e-10 and opt(np.where(paid,g,u),s)<=T+1.e-10;assert no_cheaper_upper(g,u,s,int(single.sum()),T);singles+=1
            j+=1
        if r['kind']=='explicit':assert min(fee)==paid.sum();nexp+=1
        else:
            ind=w[k+'_individual'];assert int(r['largest_single'])==ind.sum(1).max() and ind.any(0).sum()==int(r['union']);nexc+=1
        tally+=int(r['exact'])
    result=dict(status='PASS',explicit=nexp,exclusion=nexc,closed_by_original_solver=tally,individual_exclusions=singles,note='Shared upper witnesses checked directly. Lower bounds for joint MILPs are from the original solver.');print(family,result);dump('results/tables/'+family+'_joint_replay.json',result)

def verify(family):
    ts=time.perf_counter();stats=[];rows=read(family+'_spatial');data={k:list(ss)for k,ss in itertools.groupby(rows,key=lambda r:int(r['case']))};ncases=0
    for group,tag,key,d,proxy,allbounds,cost,reps in tasks(family):
        w=dict(np.load(f'results/witnesses/{family}_spatial/group{group}.npz'));assert w['tiers'].tolist()==list(STORAGE[:-2]);checks=adaptive=proofs=bs=0;n=len(d);I=np.arange(n);none=0;frozen=0
        for h in range(reps):
            index=group*reps+h;seed=45001+h;nom=np.random.default_rng(seed).permutation(I%2);sg=np.sign(d[I,nom].sum());x=sg*d[I,nom];s=1-2*nom;g=x-sg*d[I,1-nom];tie=np.random.default_rng(879317+seed).permutation(n);record=cost[I,nom];xor=record[:,-1];rank=lambda a:np.lexsort((tie,-a))
            if x.mean()<=1e-10:assert index not in data;continue
            ncases+=1;routes=w[f'{index}_routes'];p=np.unpackbits(w[f'{index}_proofs'],axis=-1,count=n).astype(bool);ss=data.pop(index);assert len(ss)==28 and p.shape==(28,3,n)
            for j,tier in enumerate(STORAGE[:-2]):
                l=x-sg*allbounds[j,int(sg>0),I,nom];u=x-sg*allbounds[j,int(sg<0),I,nom];assert np.all(l<=g+1e-10) and np.all(g<=u+1e-10)
                route=routes[j];last=max(int(r['active_quota'])for r in ss[2*j:2*j+2]);policy_replay(g,u,s,tie,route,last);adaptive+=last
                a,b=[a[np.lexsort((tie[a],-u[a]))] for a in (np.flatnonzero(s>0),np.flatnonzero(s<0))];K=min(len(a),len(b));seq=np.array([j for k in range(K) for j in sorted((a[k],b[k]),key=lambda r:-u[r])]+a[K:].tolist()+b[K:].tolist());orders=[np.argsort(tie),rank(proxy),rank(abs(x)),rank(u),rank(x),seq,route,rank(u-l)];assert np.all(np.sort(orders,axis=-1)==I);base=int(record[:,j].sum());assert base==int(ss[j*2]['summary_cost'])
                for jj,margin in enumerate(MARGINS):
                    row=ss[j*2+jj];A,B,C=p[2*j+jj];assert (row['tier'],float(row['margin']),row['a'],row['b'],int(row['seed']))==(tier,margin,key['a'],key['b'],seed)
                    T=x.sum()+n*(margin+1e-10);truth=1 if opt(g,s)>T else -1;assert bool(int(row['flip']))==(truth==1);assert (A.sum(),B.sum())==(int(row['strict_min']),int(row['sign_min']));assert xor.sum()==int(row['xor']) and record[:,-2].sum()==int(row['direct'])
                    for field,mask in [('strict',A),('sign',B)]:assert int(row[field+'_xor_bytes'])==base+xor[mask].sum();bs+=1
                    if truth==1:
                        assert np.all(B<=C) and s[C].sum()==s[A].sum()==0 and g[A].sum()>T and np.where(B,g,l)[C].sum()>T
                        k=int(A.sum()//2);assert k and sum(np.sort(g[s==sign])[::-1][:k-1].sum()for sign in (1,-1))<=T
                    else:
                        assert np.array_equal(A,B) and not C.any() and opt(np.where(A,g,u),s)<=T+1e-10
                        if h in (0,1):assert no_cheaper_upper(g,u,s,int(A.sum()),T);frozen+=1
                    proofs+=2;none+=int(B.sum()==0)
                    for method,order in zip(POLICY,orders,strict=True):
                        rankpos=np.empty(n,int);rankpos[order]=I
                        for sign in (True,False):
                            field=('sign_'if sign else '')+method;k=int(row[field]);assert int(row[field+'_xor_bytes'])==base+xor[order[:k]].sum();bs+=1;assert k>=(B if sign else A).sum()
                            assert decide(g,u,l,s,rankpos<k,T,sign)==truth
                            if k:assert decide(g,u,l,s,rankpos<k-1,T,sign)==0
                            checks+=1
        stats.append(dict(group=group,panel=tag,a=key['a'],b=key['b'],proven_sets=proofs,stops=checks,adaptive_steps=adaptive,byte_checks=bs,zero_sign=none,rechecked_exclusion_lower=frozen));print(family,group,len(stats),checks,adaptive,round(time.perf_counter()-ts,1))
    assert not data and sum(r['stops']for r in stats)==16*len(rows);save(family+'_spatial_replay',stats);res=dict(status='PASS',cases=ncases,rows=len(rows),seconds=round(time.perf_counter()-ts,3),**{k:sum(r[k]for r in stats)for k in list(stats[0])[4:]});dump('results/tables/'+family+'_spatial_replay.json',res);print(res)
if __name__=='__main__':
 for label in sys.argv[2:]:{'joint':check_joint,'spatial':verify}[label](sys.argv[1])

"""Replay mixtures, quotas and shared scenarios with exact fractions at the stored per-item scores."""
from pathlib import Path
from fractions import Fraction as Q
import sys,time,itertools,math,collections
import numpy as np
from common import read,save,dump
from shared_conditions import data,groups
T=[Q(1,10**10),Q(1,1000),Q(5,1000)]

def rat(v):return Q(float(v))
def classify(bounds,threshold):
    low,high=bounds;assert low<=high
    return 1 if low>threshold else 0 if high<=threshold else -1

def run(task):
    t=time.perf_counter();book=dict(np.load('results/witnesses/shared_'+task+'.npz'));raw={(x['panel'],int(x['pair']),int(x['sign']),x['group']):x for x in read('shared_'+task)};details=[];out=[];seen=0;singles=0;worst=Q(0)
    for tag,V,cond,names,q in data(task):
        n,r=V.shape[1:3];assert np.array_equal(book[tag+'_load'],q) and list(book[tag+'_cond'])==cond;mask=np.isfinite(V[0,:,:,0]);ii,jj=np.where(mask);numeric=[{}for _ in range(n)]
        for i,j in zip(ii,jj):numeric[i][j]=[[rat(u)for u in row]for row in V[:,i,j,:]]
        for pair,(a,b) in enumerate(itertools.combinations(range(4),2)):
            prefix=f'{tag}_{pair}';key=dict(task=task,panel=tag,a=names[a],b=names[b],n=n);info={};transfer=[];sep=[]
            for sign in (1,-1):
                d=[{j:[sign*(row[a]-row[b])for row in items]for j,items in v.items()}for v in numeric]
                def check_primal(x):
                    assert x.shape==(n,) and np.array_equal(np.bincount(x,minlength=r),q) and mask[np.arange(n),x].all()
                    scores=[z[j]for z,j in zip(d,x)];return [sum(vec,Q(0))/n for vec in zip(*scores)]
                def check_dual(conditions,wt,price):
                    assert all(w>=0 for w in wt);w=[v/sum(wt)for v in wt];pi=list(map(rat,price));assert len(pi)==r;total=sum(p*int(count)for p,count in zip(pi,q));active=[(c,u)for c,u in zip(conditions,w)if u]
                    for row in d:total+=max(sum(v[c]*u for c,u in active)-pi[j] for j,v in row.items())
                    return total/n
                one=book[f'{prefix}_{sign}_single'];dual=book[f'{prefix}_{sign}_prices'];allsep=[]
                for h,c in enumerate(cond):
                    vec=check_primal(one[h]);l=vec[h];u=check_dual([h],[Q(1)],dual[h]);assert l<=u and u-l<Q(1,10**10);worst=max(worst,u-l);singles+=1;allsep.append((l,u))
                    if c=='seed17':transfer.append(min(vec[cond.index('seed43')],vec[cond.index('seed89')]))
                sep.append(allsep)
                for label,idx in groups(cond).items():
                    orig=raw.pop((tag,pair,sign,label));assert orig['a']==names[a] and orig['b']==names[b];k=f'{prefix}_{sign}_{label}';scores=check_primal(book[k]);l=min(scores[c]for c in idx);u=check_dual(idx,list(map(rat,book[k+'_w'])),book[k+'_p']);assert l<=u and abs(float(l)-float(orig['primal']))<1e-11 and abs(float(u)-float(orig['dual']))<1e-11;assert all(abs(float(scores[i])-float(orig[c]))<1.e-11 for i,c in enumerate(cond));info[sign,label]=(l,u);seen+=1
                    details.append(dict(**key,group=label,sign=sign,lower=str(l),upper=str(u),gap=float(u-l)))
            for label,idx in groups(cond).items():
                both=tuple(min(info[1,label][k],info[-1,label][k])for k in range(2));independent=tuple(min(t[j][k]for t in sep for j in idx)for k in range(2));assert len(transfer)==2 and both[0]<=independent[1]
                for threshold in T:
                    same=classify(both,threshold);different=classify(independent,threshold);assert same!=1 or different==1
                    out.append(dict(**key,group=label,conditions=len(idx),threshold=float(threshold),separately=different,shared=same,minimum_primal=float(both[0]),minimum_dual=float(both[1]),seed17_to_both=int(min(transfer)>threshold),seed_transfer_floor=float(min(transfer))))
            print(tag,names[a],names[b],round(time.perf_counter()-t,2))
    assert not raw and seen==(36 if task=='ima' else 72);save('shared_'+task+'_checked',out);save('shared_'+task+'_rational',details)
    for (tag,k) in sorted({(r['panel'],r['group'])for r in out}):
        aa=[r for r in out if r['panel']==tag and r['group']==k and r['threshold']==1.e-10];print(tag,k,'separate shared transfer',*[dict(collections.Counter(r[x]for r in aa))for x in ('separately','shared','seed17_to_both')])
    dump(f'results/tables/shared_{task}_verified.json',dict(status='PASS',joint_bounds=seen,individual_bounds=singles,largest_individual_gap=float(worst),seconds=time.perf_counter()-t))
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)

"""Replays conditioned on public counts. The adaptive route sees a value only upon querying it."""
import numpy as np,sys,itertools,time,collections
from pathlib import Path
from common import save,read,dump
from online import pap_panels,nominal,POLICIES,MARGINS,adaptive,offline,first_decision,ordered
from certificate import exchange,TOL,min_flip
from spatial import STORAGE,MONO

POLICY=(*POLICIES,'width')

def tasks(family):
    Z=dict(np.load(f'results/scores/{family}_spatial.npz'));assert Z['storage'].tolist()==list(STORAGE)
    if family=='pap':panels=pap_panels();reps=128
    else:
        from ima_eval import pair_panels,SCORE
        panels=(q[:4] for q in pair_panels(dict(np.load(SCORE))));reps=16
    for i,(key,d,proxy,inter) in enumerate(panels):
        group=str(key['target'] if family=='pap' else key['refs']);bounds=Z[group+'_intervals'][:,:,:,i%6,:];assert np.max(np.abs(bounds[:3]-inter))<1e-11
        # Preserve the same last-bit decisions on the three common levels, after checking the independent counts.
        bounds=bounds.copy();bounds[:3]=inter
        yield i,group,key,d,proxy,bounds,Z[group+'_bytes'],reps

def run_one(key,d,proxy,bounds,cost,seed,case):
    n=len(d);idx=np.arange(n);nom=nominal(n,seed);s=1-2*nom;z=d[idx,nom];direction=1 if z.sum()>=0 else -1;x=z*direction;g=x-direction*d[idx,1-nom];total=x.sum()
    if total/n<=TOL:return [],None
    thresholds=total+n*(np.array(MARGINS)+TOL);full=exchange(g,s);flip=full>thresholds;explicit=[min_flip(g,s,q) for q in thresholds];tie=np.random.default_rng(879317+seed).permutation(n);rank=lambda a:np.lexsort((tie,-a));pos=int(direction>0);data=[];record=[];routes=[]
    base=dict(**key,case=case,n=n,seed=seed,direction=direction,nominal=total/n,opposite=(full-total)/n);bytes_by_scheme=cost[idx,nom];xor=bytes_by_scheme[:,-1];direct=bytes_by_scheme[:,-2];total_xor=int(xor.sum());total_direct=int(direct.sum());assert np.all((direct>0)&(xor>0));values={}
    for h,tier in enumerate(STORAGE[:-2]):
        l=x-direction*bounds[h,pos,idx,nom];u=x-direction*bounds[h,1-pos,idx,nom];assert np.all(l<=g+1e-10) and np.all(g<=u+1e-10)
        # Only this retrospective call may inspect an unrevealed alternative while choosing a paid set.
        sol=offline(g,l,u,s,thresholds,flip,explicit);fee=int(bytes_by_scheme[:,h].sum());values[tier]=np.array([(len(p),len(q))for p,q,_,_,_ in sol])
        orders={'random':np.argsort(tie),'model_disagreement':rank(proxy),'absolute_nominal':rank(abs(x)),'potential':rank(u),'signed_nominal':rank(x),'quota_pair':ordered(u,s,tie),'width':rank(u-l)}
        active,route=adaptive(g,u,s,tie,thresholds);orders['active_quota']=np.r_[route,np.setdiff1d(idx,route)];routes.append(orders['active_quota'].astype(np.int16))
        for j,t in enumerate(thresholds):
            paid,q,alt,val,price=sol[j];Z=np.zeros((3,n),bool);Z[0,paid]=True;Z[1,q]=True;Z[2,alt]=True;record.append(np.packbits(Z,axis=1))
            row=dict(**base,tier=tier,margin=MARGINS[j],flip=int(flip[j]),strict_min=len(paid),sign_min=len(q),mean_width=float(np.mean(u-l)),public_lower=exchange(l,s)/n,public_upper=exchange(u,s)/n,summary_cost=fee,direct=total_direct,xor=total_xor,strict_xor_bytes=fee+int(xor[paid].sum()),sign_xor_bytes=fee+int(xor[q].sum()))
            for name in POLICY:
                o=orders[name];zeta,judge=first_decision(o,g,u,s,t);sign,judge2=first_decision(o,g,u,s,t,l)
                assert judge==judge2 and (judge==1)==flip[j] and zeta>=len(paid) and len(q)<=sign<=zeta
                if name=='active_quota':assert (zeta,judge)==active[j]
                row[name]=zeta;row['sign_'+name]=sign
                if name in POLICY:
                    row[name+'_xor_bytes']=fee+int(xor[o[:zeta]].sum());row['sign_'+name+'_xor_bytes']=fee+int(xor[o[:sign]].sum())
            data.append(row)
    for chain in MONO:
        for p,q in zip(('none',)+chain,chain):assert (values[p]>=values[q]).all(),(key,seed,p,q,values[p],values[q])
    return data,(np.stack(routes),np.stack(record))

def part(args):
    family,test,job=args;i,group,key,d,proxy,bounds,cost,reps=job;out=[];routes={};t=time.perf_counter();folder=Path('results/witnesses')/(family+'_spatial');folder.mkdir(exist_ok=True)
    for h in range(1 if test else reps):
        case=i*reps+h;r,w=run_one(key,d,proxy,bounds,cost,45001+h,case);out.extend(r)
        if w is not None:routes[str(case)+'_routes'],routes[str(case)+'_proofs']=w
    if not test:
        save(f'{family}_spatial_part{str(i).zfill(2)}',out);np.savez_compressed(folder/f'group{i}.npz',tiers=STORAGE[:-2],margins=MARGINS,**routes)
    print(family,i,group,len(out),'s',round(time.perf_counter()-t,2));return len(out)

def main(family,test=False,workers=2):
    start=time.perf_counter();jobs=[(family,test,job)for job in tasks(family)]
    if test:jobs=jobs[::6]
    if workers==1:N=[part(job)for job in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers)as pool:N=list(pool.map(part,jobs))
    if not test:
        out=[]
        for i in range(len(jobs)):out+=read(f'{family}_spatial_part{str(i).zfill(2)}')
        key=lambda r:(r['target'],r.get('refs',''),r['a'],r['b'],r['seed'],r['tier'],r['margin']);base={key(r):r for r in read(family+'_queries')};check=0
        for row in out:
            if row['tier'] in ('none','area','area_overlap'):
                ref=base[key(row)];assert all(row[k]==ref[k]for k in ['flip','strict_min','sign_min',*POLICIES]),(key(row),row,ref);check+=1
        assert check==len(base);save(family+'_spatial',out)
    print('done',family,len(N),sum(N),round(time.perf_counter()-start,1))
if __name__=='__main__':main(sys.argv[1],'--test' in sys.argv,1 if '--serial' in sys.argv else 2)

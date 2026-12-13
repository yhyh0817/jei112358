"""Frozen IMA++ score construction and audit. All array axes are documented at construction."""
from pathlib import Path
import numpy as np,itertools,sys,time,collections,cv2,json,hashlib
from ortools.graph.python import min_cost_flow
from certificate import sample_nom,assignment,dual_bound,flip_multi,TOL
from geometry import envelope,scores_from_counts
from summary_bounds import both
from common import save,dump
from bsds_audit import possible_winner,random_swaps
from online import study,TIERS,POLICIES,MARGINS
cv2.setNumThreads(1)
KINDS=('unet','resunet','fpn','atrous');SEEDS=(17,43,89);P=160**2;PAIRS=list(itertools.combinations(range(4),2));CONDS=('main','seed17','seed43','seed89','threshold40','threshold60','iou');TAGS=('primary','manual','with_auto','dedup','black_frame');READERS=[f'A{k:02d}' for k in range(16)]
SCORE='results/scores/ima.npz'

def count(x):return np.bitwise_count(x).sum(-1,dtype=np.int64)
def packed(x):return np.packbits(x.reshape(len(x),-1),axis=1)

def build_scores():
    ts=time.perf_counter();z=dict(np.load('cache/ima/test.npz'));id=z['ids'];item=z['item'];meta=z['meta'];n=len(id);m=len(item);assert n==2394 and np.all(np.diff(item)>=0);zz=dict(np.load('cache/ima/ids.npz'));assert np.array_equal(zz['ids'],id)
    idx=np.searchsorted(item,np.arange(n+1));sub=np.arange(m)-idx[item];width=np.diff(idx).max();h=packed(z['y']);area=count(h);black=np.array([(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)<=12).mean() for x in z['x']]);ref_overlap=np.zeros((m,width),np.int64)
    for i in range(n):
        s=slice(idx[i],idx[i+1]);a=h[s];ref_overlap[s,:len(a)]=count(a[:,None]&a[None,:]);assert np.array_equal(np.diag(ref_overlap[s,:len(a)]),area[s])
    out=np.empty((7,m,4),float);pred_area=np.empty((n,4),np.int64);ref_pred=np.empty((m,4),np.int64);maskpack=[];qc=[]
    for a,name in enumerate(KINDS):
        mean=np.zeros((n,160,160),np.float32);probs=[]
        for seed in SEEDS:
            path=Path(f'results/predictions/ima_{name}_{seed}.npz');log=json.loads(Path(f'logs/ima_{name}_{seed}.json').read_text());assert hashlib.sha256(path.read_bytes()).hexdigest()==log['prediction_sha256']
            with np.load(path) as f:
                assert np.array_equal(f['ids'],id);v=f['probs'];assert np.all((v>=0)&(v<=1));mean+=v;probs.append(packed(v>=.5))
        del v;mean/=3;L=[packed(mean>=.5),*probs,packed(mean>=.4),packed(mean>=.6)];del mean
        for ci,y in enumerate(L):
            b=count(y);ab=count(h&y[item]);out[ci,:,a]=scores_from_counts(area,b[item],ab)
            qc.append(dict(model=name,condition=CONDS[ci],empty=int((b==0).sum()),full=int((b==P).sum()),predicted_area_mean=b.mean(),count=n))
            if not ci:
                pred_area[:,a]=b;ref_pred[:,a]=ab;maskpack.append(y);union=area+b[item]-ab;out[6,:,a]=np.divide(ab,union,out=np.ones(m),where=union!=0)
        print('scored',name,'s',round(time.perf_counter()-ts,2))
    assert np.isfinite(out).all() and np.allclose(out[6],out[0]/(2-out[0]),atol=1e-13,rtol=0);save('ima_predictions_qc',qc)
    overlap=np.empty((n,6),np.int64);triple=np.empty((m,6),np.int64)
    for j,(a,b) in enumerate(PAIRS):
        p=maskpack[a]&maskpack[b];overlap[:,j]=count(p);triple[:,j]=count(h&p[item]);l=-envelope(pred_area[:,b],pred_area[:,a],overlap[:,j]);u=envelope(pred_area[:,a],pred_area[:,b],overlap[:,j]);d=out[0,:,a]-out[0,:,b];assert np.all(l[item]<=d+1e-11) and np.all(d<=u[item]+1e-11)
    np.savez_compressed('cache/ima/main_predictions.npz',pred=np.stack(maskpack,1));np.savez_compressed(SCORE,values=out,ids=id,models=KINDS,pairs=PAIRS,conditions=CONDS,readers=READERS,item=item,slot=sub,meta=meta,ref=area,ref_overlap=ref_overlap,ref_pred=ref_pred,area=pred_area,overlap=overlap,triple=triple,dup=zz['duplicate'],black=black)
    print('IMA++ scores',out.shape,'s',round(time.perf_counter()-ts,2));return dict(np.load(SCORE))

def panel(z,tag):
    tools={'manual':{'T1'},'with_auto':{'T1','T2','T3'}}.get(tag,{'T1','T2'});n=len(z['ids']);ix=np.full((n,len(READERS)),-1,int)
    for k,(r,t,level,f) in enumerate(z['meta']):
        if t not in tools:continue
        i=z['item'][k];j=READERS.index(r);a=ix[i,j]
        if a<0 or (t,f)<tuple(z['meta'][a,[1,3]]):ix[i,j]=k
    keep=(ix>=0).sum(1)>=2
    if tag=='dedup':keep&=~z['dup']
    if tag=='black_frame':keep&=z['black']<=.1
    rows=np.flatnonzero(keep);return rows,ix[rows]

def intervals(z,rows,nominal,alt,pair):
    # Call only on observed indices. A/B are predictions, R the known nominal, H the hidden alternative.
    a,b=PAIRS[pair];A=z['area'][rows,a];B=z['area'][rows,b];ab=z['overlap'][rows,pair];r=nominal;h=alt
    assert np.all(z['item'][r]==rows) and np.all(z['item'][h]==rows) and r.min()>=0 and h.min()>=0
    args=(A,B,ab,z['ref'][h],P);summ=(z['ref'][r],z['ref_pred'][r,a],z['ref_pred'][r,b],z['triple'][r,pair],z['ref_overlap'][r,z['slot'][h]])
    inter=np.stack([np.stack([-envelope(B,A,ab),envelope(A,B,ab)]),np.stack(both(*args)),np.stack(both(*args,summ))]);gap=z['values'][0,h,a]-z['values'][0,h,b]
    assert (inter[:,0]<=gap+1e-10).all() and (inter[:,1]>=gap-1e-10).all();assert (inter[1:,0]>=inter[:-1,0]-1e-10).all() and (inter[1:,1]<=inter[:-1,1]+1e-10).all();return inter

def pair_panels(z):
    rows,idx=panel(z,'primary')
    for h,k in itertools.combinations(range(16),2):
        ok=(idx[:,h]>=0)&(idx[:,k]>=0)
        if ok.sum()<40:continue
        ids=rows[ok];refs=idx[ok][:,[h,k]];x=z['values'][0,refs];A=z['area'][ids]
        for j,(a,b) in enumerate(PAIRS):
            top=np.stack([intervals(z,ids,refs[:,r],refs[:,1-r],j)for r in range(2)],axis=-1);proxy=1-scores_from_counts(A[:,a],A[:,b],z['overlap'][ids,j]);d=x[:,:,a]-x[:,:,b]
            yield dict(dataset='ima',site='all',target='lesion',a=KINDS[a],b=KINDS[b],refs=READERS[h]+'-'+READERS[k]),d,proxy,top,ids,refs

def four_panel():
    from sparse_four import select_four
    z=dict(np.load(SCORE));rows,idx=panel(z,'primary');s=select_four(idx>=0);ok=(idx[:,s]>=0).sum(1)>=2;rows=rows[ok];idx=idx[ok][:,s];x=z['values'][0,idx];x[idx<0]=np.nan;names=z['readers'][s];print('Four selected',names,len(rows),int((idx>=0).sum()))
    def env(nom,pair,sign):
        i,j=np.where(idx>=0);r=idx[i,nom[i]];h=idx[i,j];v=intervals(z,rows[i],r,h,pair);bound={}
        for l,tier in ((0,'none'),(2,'area_overlap')):
            val=np.full_like(x[:,:,0],np.nan);val[i,j]=sign*v[l,int(sign<0)];bound[tier]=val
        return bound
    return 'primary',rows,s,x,z['models'],names,env

def queries(test=False):
    z=dict(np.load(SCORE));out=[];witness={};ct=0;ts=time.perf_counter();ties=[]
    for j,(key,d,proxy,inter,ids,refs) in enumerate(pair_panels(z)):
        if test and j%6!=0:continue
        for seed in range(45001,45001+(1 if test else 16)):
            r=np.random.default_rng(seed).permutation(np.arange(len(d))%2)
            if abs(d[np.arange(len(d)),r].mean())<=TOL:ties.append(dict(**key,seed=seed));continue
            result,obs=study(key,d,proxy,inter,seed,True,ct);out.extend(result);witness[f'{ct}_orders'],witness[f'{ct}_proofs']=obs;witness[f'{ct}_rows']=ids;ct+=1
        print('two-reader replay',key['refs'],key['a'],key['b'],len(d),ct,round(time.perf_counter()-ts,1))
    if not test:
        save('ima_queries',out);dump('results/tables/ima_query_ties.json',ties);np.savez_compressed('results/witnesses/ima_queries.npz',policies=POLICIES,tiers=TIERS,margins=MARGINS,**witness)

def opt(v,q,maximum=False):
    """Fast sparse integer flow for candidate, continuous primal-dual certificate. Floating fallback on any gap."""
    cost=-v if maximum else v;n,r=v.shape;i,j=np.nonzero(np.isfinite(v));ii=np.arange(n)
    solver=min_cost_flow.SimpleMinCostFlow();arcs=solver.add_arcs_with_capacity_and_unit_cost(i,n+j,np.ones(len(i),np.int64),np.rint(cost[i,j]*1.e11).astype(np.int64));solver.set_nodes_supplies(np.arange(n+r),np.r_[np.ones(n,np.int64),-q]);status=solver.solve()
    if status==solver.OPTIMAL:
        f=solver.flows(arcs).astype(bool);assert np.array_equal(i[f],ii);sol=j[f];assert np.array_equal(np.bincount(sol,minlength=r),q)
        try:
            err=dual_bound(v,sol,maximum)[0]
            if abs(err)<1.e-10:return v[ii,sol].sum(),sol,err
        except AssertionError:pass
    score,sol=assignment(v,q,maximum);err=dual_bound(v,sol,maximum)[0];return score,sol,err

def compare(v,nom,q,a,b):
    n=len(v);x=v[:,:,a];y=v[:,:,b];d=x-y;ii=np.arange(n);lo,j,e0=opt(d,q);hi,k,e1=opt(d,q,True);nomval=d[ii,nom].sum()
    lower=np.nanmin(d,1).sum();upper=np.nanmax(d,1).sum();u0=(np.nanmin(x,1)-np.nanmax(y,1)).sum();u1=(np.nanmax(x,1)-np.nanmin(y,1)).sum()
    assert u0-1.e-8<=lower<=lo+1.e-8 and lo-1.e-8<=nomval<=hi+1.e-8 and hi-1.e-8<=upper<=u1+1.e-8
    scores=dict(nominal=nomval/n,full=np.nanmean(d,axis=1).mean(),low=lo/n,high=hi/n,width=(hi-lo)/n,free_low=lower/n,free_high=upper/n,unpaired_low=u0/n,unpaired_high=u1/n,reverse=int(lo<-TOL*n and hi>TOL*n),dual_gap=max(abs(e0),abs(e1))/n)
    for z in [.001,.002,.005,.01]:scores[f'both_{int(z*1000):03d}']=int(lo<-z*n and hi>z*n)
    return scores,j,k

def minimum_change(d,nom,a,b,limit=30):
    idx=np.arange(len(nom));orig=d[idx,nom];sg=1 if orig.sum()>0 else -1;extreme=a if sg>0 else b;target=abs(orig.sum());g=sg*(orig[:,None]-d)
    assert g[idx,extreme].sum()>target and target>1e-10
    st=time.perf_counter();choice,res=flip_multi(g,nom,target,time_limit=limit,eps=1e-8);lb=0 if res.mip_dual_bound is None or not np.isfinite(res.mip_dual_bound) else int(np.ceil(res.mip_dual_bound-1e-6))
    if choice is None:choice=extreme
    assert np.array_equal(np.sort(nom),np.sort(choice)) and np.isfinite(d[idx,choice]).all() and sg*d[idx,choice].sum()<0
    ub=int(np.count_nonzero(choice!=nom));assert lb<=ub;return dict(change_seconds=time.perf_counter()-st,change_lower=lb,change_upper=ub,change_status=res.status,change_exact=int(lb==ub),after=d[idx,choice].mean()),choice

def do_audit(test=False):
    z=dict(np.load(SCORE));rowsout=[];wins=[];qc=[];loads=[];t0=time.perf_counter();contr=[];stats=[]
    for tag in TAGS:
        rows,ix=panel(z,tag);mask=ix>=0;n=len(rows);ii=np.arange(n);v=z['values'][:,ix];v[:,~mask]=np.nan;R=v[0];assert np.array_equal(np.isfinite(R[:,:,0]),mask)
        ids=np.where(mask);features=collections.Counter(z['meta'][ix[ids],1]);qcx=dict(panel=tag,n=n,slots=int(mask.sum()),alternate=int(mask.sum()-n),provider_count=int((mask.sum(0)>0).sum()),creator_ids=' '.join(z['readers'][mask.sum(0)>0]),duplicate_flags=int(z['dup'][rows].sum()),T1=features['T1'],T2=features['T2'],T3=features['T3']);qc.append(qcx);print(qcx)
        obs=dict(rows=rows,references=ix);u=np.random.default_rng(97212).random((n,1));add=np.where(mask,u+np.random.default_rng(2024).normal(size=(1,16)),np.nan)
        for model in range(4):
            for ci,cond in enumerate(CONDS):stats.append(dict(panel=tag,condition=cond,model=KINDS[model],mean=np.nanmean(v[ci,:,:,model],axis=1).mean(),macro_sd=np.nanmean(v[ci,:,:,model],axis=1).std(ddof=1)))
        for rep in range(2 if test else 32):
            seed=20261212+rep;nom,q=sample_nom(mask,seed);obs[f'nom_{rep}']=nom;obs[f'q_{rep}']=q;loads.append(dict(panel=tag,seed=seed,n=n,q=' '.join(map(str,q)),active=int(sum(q>0))))
            low=opt(add,q)[0]/n;high=opt(add,q,True)[0]/n;assert abs(low-high)<1.e-10;contr.append(dict(panel=tag,seed=seed,additive_width=high-low))
            if rep==0 and not test:
                for m,name in enumerate(KINDS):
                    lead,al,upper,status=possible_winner(R,q,m,30);wins.append(dict(panel=tag,model=name,max_min_lead=lead,upper_bound=upper,status=status,strict_winner=int(lead>TOL),impossible=int(upper<-TOL)))
                    if al is not None:obs[f'winner_{m}']=al
                if tag=='primary':
                    paths=[]
                    for t in range(4):
                        init=nom if t==0 else opt(np.where(mask,np.random.default_rng(3182+t).normal(size=mask.shape),np.nan),q)[1];path,ac,nd=random_swaps(R,init,77391+t);paths.append(path);contr[-1][f'walk{t}_accept']=ac;contr[-1][f'walk{t}_distinct']=nd
                    obs['walk_scores']=np.stack(paths)
            for ci,condition in enumerate(CONDS):
                if ci>0 and (rep>0 or tag!='primary'):continue
                cur=v[ci]
                for j,(a,b) in enumerate(PAIRS):
                    desc,lo,hi=compare(cur,nom,q,a,b);obs[f'lo_{rep}_{ci}_{j}']=lo;obs[f'hi_{rep}_{ci}_{j}']=hi
                    if not rep and not ci and desc['reverse'] and abs(desc['nominal'])>TOL and not test:
                        result,k=minimum_change(cur[:,:,a]-cur[:,:,b],nom,lo,hi);desc.update(result);obs[f'min_{j}']=k
                    if not rep and not ci and tag=='primary' and not test:
                        d=obs['walk_scores'][:,:,a]-obs['walk_scores'][:,:,b];desc['sample_opposite']=(d*np.sign(desc['full'])<-TOL).mean();desc['walk_min']=d.min();desc['walk_max']=d.max()
                    rowsout.append(dict(panel=tag,n=n,seed=seed,condition=condition,a=KINDS[a],b=KINDS[b],**desc))
            if rep%8==0:print('audit',tag,rep,len(rowsout),round(time.perf_counter()-t0,2))
        if not test:
            save('ima_audit',rowsout);save('ima_winners',wins);save('ima_panels',qc);save('ima_loads',loads);save('ima_controls',contr);save('ima_models',stats);np.savez_compressed('results/witnesses/ima_'+tag+'.npz',**obs)
    print('finished',len(rowsout),len(wins),'max gap',max(r['dual_gap'] for r in rowsout),'s',round(time.perf_counter()-t0,2))

def smoke():
    rng=np.random.default_rng(11042);cnt=0
    for n in [12,36,67,112,220]:
        for j in range(20):
            v=rng.random((n,16,4));missing=rng.random((n,16))<.8;missing[np.arange(n),rng.integers(0,16,n)]=False;v[missing]=np.nan;nom,q=sample_nom(~missing,j);r,x,y=compare(v,nom,q,0,1)
            for sign,k in ((False,'low'),(True,'high')):assert abs(assignment(v[:,:,0]-v[:,:,1],q,sign)[0]/n-r[k])<1e-12;cnt+=1
    print('sparse solver v. independent Hungarian',cnt,'PASS')
if __name__=='__main__':
    for arg in sys.argv[1:]:{'scores':build_scores,'audit':do_audit,'queries':queries,'smoke':smoke,'test':lambda:(do_audit(True),queries(True))}[arg]()

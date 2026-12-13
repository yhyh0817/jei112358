"""Independent checks for primary score construction, exact endpoints, witnesses and retention.
Runs after the audit. Uses no solving or certificate code from the main experiment.
"""
import itertools,csv,sys,time,hashlib
import numpy as np
from pathlib import Path
from common import read,save,dump
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
I=lambda n:np.arange(n)
PAIRS=list(itertools.combinations(range(4),2))

def same(x,y,tol=2.e-11):
    gap=np.max(np.abs(np.asarray(x,float)-np.asarray(y,float)))
    assert gap<=tol,(gap,np.shape(x),np.shape(y));return gap

def conf(y,p):
    tp=np.count_nonzero(y&p,axis=(-2,-1));uni=np.count_nonzero(y|p,axis=(-2,-1));d=tp+uni
    return np.divide(2*tp,d,out=np.ones_like(tp,float),where=d>0),np.divide(tp,uni,out=np.ones_like(tp,float),where=uni>0)

def boundaries(y,p):
    a,b=(np.argwhere(mask&~binary_erosion(mask,border_value=0)) for mask in (y,p))
    if not len(a) or not len(b):return [float(len(a)==len(b))]*3
    x=cKDTree(a).query(b)[0];t=cKDTree(b).query(a)[0];out=[]
    for dist in (2,1,3):
        v=(x<=dist).mean();w=(t<=dist).mean();out.append(2*v*w/(v+w) if v+w else 0.)
    return out

def pred(name,ids):
    p=Path('results/predictions')/(name+'.npz');
    with np.load(p) as w:
        assert np.array_equal(w['ids'],ids);a=w['probs']
    assert np.isfinite(a).all() and a.dtype==np.float16
    return a

def variants(arr):
    m=np.add(np.add(arr[0],arr[1],dtype=np.float32),arr[2],dtype=np.float32)/3.
    yield m>=.5
    for a in arr:yield a>=.5
    yield m>=.4;yield m>=.6

def check_scores(family):
    ts=time.perf_counter();z=dict(np.load('results/scores/'+family+'.npz'));v=z['values'];summary=[]
    if family=='pap':
        with np.load('cache/pap/all.npz')as f:y=f['y'].astype(bool).transpose(0,1,4,2,3);ids=f['ids'];fold=f['fold']
        plan={r['eye']:int(r['fold']) for r in csv.DictReader(open('protocol/pap_folds.csv',encoding='utf-8-sig'))};assert [plan[k]for k in ids]==fold.tolist()
        assert np.array_equal(ids,z['eye_ids']) and len(set(ids))==488 and np.array_equal(fold[::2],fold[1::2])
        assert np.all(np.array([a[:-2]==b[:-2] for a,b in zip(ids[::2],ids[1::2])])) and len(set(a[:-2] for a in ids))==244
        eye=z['eye'];same((eye[:,::2]+eye[:,1::2])/2,v.transpose(0,2,1,3,4));out=np.empty_like(eye)
        for f in range(4):
            ix=np.flatnonzero(fold==f);assert len(ix)==122
            for j,m in enumerate(z['models']):
                arr=[pred(f'pap_{m}_{r}_{f}',ids[ix]) for r in [17,43,89]]
                for h,mask in enumerate(variants(arr)):
                    for r in [0,1]:
                        di,iu=conf(y[ix,r],mask);out[h,ix,:,r,j]=di
                        if h==0:
                            out[6,ix,:,r,j]=iu
                            for a,k in enumerate(ix):
                                for target in [0,1]:out[7:,k,target,r,j]=boundaries(y[k,r,target],mask[a,target])
                del arr
            print('raw PAPILA fold',f,same(out[:,ix],eye[:,ix]),round(time.perf_counter()-ts,1))
        original=eye
    elif family=='ima':
        with np.load('cache/ima/test.npz') as f:y=f['y'].astype(bool);ids=f['ids'];ix=f['item'];assert np.array_equal(ix,z['item']) and np.array_equal(f['meta'],z['meta']) and np.array_equal(ids,z['ids'])
        original=v;out=np.empty_like(v)
        for j,m in enumerate(z['models']):
            arr=[pred(f'ima_{m}_{r}',ids) for r in [17,43,89]]
            for h,mask in enumerate(variants(arr)):
                mask=mask.reshape(len(ids),160,160)
                for start in range(0,len(y),96):
                    t=slice(start,start+96);di,iu=conf(y[t],mask[ix[t]]);out[h,t,j]=di
                    if not h:out[6,t,j]=iu
            del arr;print('raw IMA++',m,same(out[:,:,j],original[:,:,j]),round(time.perf_counter()-ts,1))
    for h,label in enumerate(z['conditions']):summary.append(dict(condition=label,n=original[h].size,max_error=same(original[h],out[h])))
    save(family+'_score_check',summary);print('reproduced raw scores',family,original.size,round(time.perf_counter()-ts,1))

def endpoint(d,x,q,side,expected):
    n,m=d.shape;assert x.shape==(n,) and x.min()>=0 and x.max()<m and np.array_equal(np.bincount(x,minlength=m),q);v=d[I(n),x];same(v.mean(),expected)
    # Floor reader-to-reader exchange gain with 2 extra outward units. With scores in [-1,1]
    # total variation of binary64 subtraction and scaling is below .01 integer units.
    # Nonpositive gains on all cycles imply regret less than 4 / 1e13 per row.
    i,j=np.where(np.isfinite(d));g=np.floor(side*1.e13*(d[i,j]-v[i])).astype(np.int64)-2
    W=np.full((m,m),-10**16,np.int64);np.fill_diagonal(W,0);np.maximum.at(W,(x[i],j),g)
    for r in range(m):
        W=np.maximum(W,W[:,r,None]+W[None,r,:]);assert np.max(np.diag(W))==0
    price=W.max(0);assert (g<=price[j]-price[x[i]]).all();return len(g)

def verify_winner(V,q,y,model,reported):
    n,m,k=V.shape;assert np.array_equal(np.bincount(y,minlength=m),q);scores=V[I(n),y].mean(0);same(scores[model]-np.delete(scores,model).max(),reported)

def width(h,selected):
    n=len(h);sel=np.ones(n,bool);sel[selected]=False;A=np.sort(h[sel],axis=0);k=len(A)//2;assert len(A)==2*k
    return (A[k:].sum(0)-A[:k].sum(0))/n

def best_curve(x):
    # Enumerate every median center, then retain its nearest N points, for each possible N.
    n=len(x);dist=np.sort(np.abs(x[None,:]-x[:,None]),axis=1);s=np.c_[np.zeros(n),np.cumsum(dist,axis=1)];return np.min(s[:,n::-2],axis=0)/n

def check_pap():
    z=dict(np.load('results/scores/pap.npz'));w=dict(np.load('results/witnesses/pap.npz'));v=z['values'];names=z['models'].tolist();conds=z['conditions'].tolist();tg=z['targets'].tolist();n=244;q=[122,122];out={};ct=edges=0
    for r in read('pap_all'):
        t=tg.index(r['target']);h=conds.index(r['condition']);a,b=[names.index(r[k]) for k in ['a','b']];j=PAIRS.index((a,b));d=v[h,t,:,:,a]-v[h,t,:,:,b];same(d.mean(0),[r['reader1'],r['reader2']]);same(d.mean(),r['mean'])
        for side,key,field in [(-1,'lo','low'),(1,'hi','high')]:
            edges+=endpoint(d,w[f'{key}_{h}_{t}_{j}'],q,side,r[field]);ct+=1
        if h:continue
        hold=w['bootstrap'];sample=d[hold];delta=np.sort(sample[:,:,0]-sample[:,:,1],axis=1);base=sample[:,:,1].sum(1);same(w[f'boot_{t}_{j}'],np.array([sample.mean((1,2)),(base+delta[:,:122].sum(1))/n,(base+delta[:,122:].sum(1))/n]))
        for mi,method in enumerate(['balanced','independent']):
            bits=np.unpackbits(w['mc_'+method],count=n,axis=1).astype(bool);expect=w[f'mc_{t}'][mi,:,j];assert method!='balanced' or np.all(bits.sum(1)==122)
            for k in range(0,len(bits),2000):same(np.where(bits[k:k+2000],d[:,0],d[:,1]).mean(1),expect[k:k+2000])
    assert ct==240
    for r in read('pap_winners'):
        t=tg.index(r['target']);k=names.index(r['model']);verify_winner(v[0,t],q,w[f'winner_{t}_{k}'],k,r['lead'])
    out.update(endpoints=ct,edges=edges,winners=len(read('pap_winners')),bootstrap_reconstructions=5000*12,mc_reconstructions=100000*24,regret_mean_below=4.e-13)
    W=dict(np.load('results/witnesses/pap_retention.npz'));allrows=read('pap_retention');cnt=rnd=0
    for t,tag in enumerate(tg):
        orders=W[f'perms_{t}'];assert (np.sort(orders,axis=1)==np.arange(n)).all()
        for j,(a,b) in enumerate(PAIRS):
            d=v[0,t,:,:,a]-v[0,t,:,:,b];x=(d[:,0]-d[:,1])/2;selected=np.unpackbits(W[f'selected_{t}_{j}'],count=n,axis=1).astype(bool);assert np.array_equal(selected.sum(1),I(n//2+1)*2)
            rows=[r for r in allrows if (r['target'],r['a'],r['b'])==(tag,names[a],names[b])];assert len(rows)==123;same(best_curve(x),[r['oracle']for r in rows]);cached=W[f'random_{t}'][:,:,j]
            for k,r in enumerate(rows):
                assert int(r['retained'])==k*2;same(width(x,selected[k]),r['oracle']);cnt+=1
                for method in ('label_disagree','model_disagree','prob_disagree','abs_interaction','centered'):same(width(x,W[f'{method}_{t}_{j}'][:k*2]),r[method])
                vals=np.sort(x[orders[:,2*k:]],axis=1);p=vals.shape[1]//2;rad=(vals[:,p:].sum(1)-vals[:,:p].sum(1))/n;same(rad,cached[:,k]);same(np.median(rad),r['random_median']);rnd+=len(rad)
    out.update(optimal_retention=cnt,random_retention=rnd);return out

def check_shared():
    z=dict(np.load('results/scores/pap.npz'));w=dict(np.load('results/witnesses/pap_joint_retention.npz'));v=z['values'];tg=z['targets'].tolist();ct=0
    for r in read('pap_retention_joint'):
        t=tg.index(r['target']);b=int(r['retained']);sel=w[f'common_{t}_{b}'];assert len(set(sel))==len(sel)==b
        H=np.array([(v[0,t,:,0,a]-v[0,t,:,0,u]-v[0,t,:,1,a]+v[0,t,:,1,u])/2 for a,u in PAIRS]).T
        same(max(width(H,sel)),r['upper']);assert float(r['lower'])<=float(r['upper'])+1e-8;ct+=1
    assert ct==6;return dict(witnesses=ct,scope='primal feasibility only, solver lower bounds not independently certified')

def check_ima():
    z=dict(np.load('results/scores/ima.npz'));names=z['models'].tolist();conds=z['conditions'].tolist();out={};ct=edges=wins=minup=miss=0;sup=0
    for tag in ('primary','manual','with_auto','dedup','black_frame'):
        w=dict(np.load('results/witnesses/ima_'+tag+'.npz'));ix=w['references'];n=len(ix);V=z['values'][:,ix];V[:,ix<0]=np.nan;ii,jj=np.where(ix>=0);assert np.array_equal(z['item'][ix[ii,jj]],w['rows'][ii]);assert np.array_equal(z['meta'][ix[ii,jj],0],z['readers'][jj]);assert np.all((ix>=0).sum(1)>=2)
        assert tag=='with_auto' or not np.any(z['meta'][ix[ii,jj],1]=='T3')
        for r in read('ima_audit'):
            if r['panel']!=tag:continue
            h=conds.index(r['condition']);rep=int(r['seed'])-20261212;a,b=[names.index(r[k]) for k in ['a','b']];j=PAIRS.index((a,b));d=V[h,:,:,a]-V[h,:,:,b];o=w[f'nom_{rep}'];q=w[f'q_{rep}'];assert np.array_equal(q,np.bincount(o,minlength=16));same(d[I(n),o].mean(),r['nominal']);same(np.nanmean(d,1).mean(),r['full'])
            for side,key,field in [(-1,'lo','low'),(1,'hi','high')]:edges+=endpoint(d,w[f'{key}_{rep}_{h}_{j}'],q,side,r[field]);ct+=1
            if r['change_upper']:
                sel=w[f'min_{j}'];assert np.array_equal(np.sort(sel),np.sort(o)) and np.count_nonzero(o!=sel)==int(r['change_upper']);assert d[I(n),sel].mean()*float(r['nominal'])<0;minup+=1
        for r in read('ima_winners'):
            if r['panel']!=tag:continue
            k=names.index(r['model']);key=f'winner_{k}'
            if key in w:verify_winner(V[0],w['q_0'],w[key],k,r['max_min_lead']);wins+=1
            else:miss+=1
        print('IMA',tag,ct,edges,wins)
    assert ct==1992 and wins+miss==20
    return dict(endpoints=ct,edges=edges,winners=wins,missing_winners=miss,min_change_witnesses=minup,regret_mean_below=4.e-13)

def smoke():
    z=np.load('results/scores/bsds_color.npz')['values'][0];w=dict(np.load('results/witnesses/bsds_color.npz'));n=len(z);q=np.bincount(w['nom'],minlength=z.shape[1]);ct=0
    for a,b in PAIRS:
        d=z[:,:,a]-z[:,:,b]
        for side,key in [(-1,'lo'),(1,'hi')]:
            x=w[f'{key}_0_{a}_{b}'];endpoint(d,x,q,side,d[I(n),x].mean());ct+=1
    from certificate import trim
    for m in [6,14,94,244]:
        h=np.random.default_rng(10).normal(size=m);same(best_curve(h),np.array([t[0] for t in trim(h)])/m)
    print('smoke',ct,'BSDS endpoints and 4 retention curves')
if __name__=='__main__':
    for k in sys.argv[1:]:
        ts=time.perf_counter()
        if k=='smoke':smoke();continue
        if k.endswith('_scores'):check_scores(k.split('_')[0]);continue
        result={'pap':check_pap,'ima':check_ima,'shared':check_shared}[k]();result.update(status='PASS',seconds=time.perf_counter()-ts);print(k,result);dump('results/tables/'+k+'_panel_replay.json',result)

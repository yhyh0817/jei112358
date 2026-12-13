"""Additional model families. The original task matrices are kept intact."""
import numpy as np,sys,itertools,json,time,cv2,hashlib
from pathlib import Path
from common import save,dump,read
from score_bsds import response,edge,dist
from online import nominal,study,TIERS,POLICIES,MARGINS
from ima_eval import KINDS,SEEDS,compare,panel,SCORE,packed,count,opt
from bsds_audit import possible_winner
from geometry import envelope,scores_from_counts as dice
from summary_bounds import both
from certificate import sample_nom,TOL
cv2.setNumThreads(1)
EXTRA=('rn18','swin');MODELS=KINDS+EXTRA;CONDS=('main','seed17','seed43','seed89');PAIRS=list(itertools.combinations(range(6),2));NEW=[(a,b)for a,b in PAIRS if b>=4]

def file(task,m,s,f=0):
    tag=f'{task}_{m}_{s}' + ('' if task=='ima' and m in KINDS else f'_{f}')
    if m in EXTRA:tag='probe_'+tag
    name=Path('results/predictions')/(tag+'.npz')
    if m in EXTRA:
        with open(name,'rb')as v:assert hashlib.file_digest(v,'sha256').hexdigest()==json.loads(Path('logs/'+tag+'.json').read_text())['prediction_sha256']
    return np.load(name)

def archive(tag,V,ids,readers):
    assert V.shape==(4,len(ids),len(readers),6) and np.all(np.isfinite(V)==np.isfinite(V[0:1,:,:,:1])) and 0<=np.nanmin(V)<=np.nanmax(V)<=1
    np.savez_compressed('results/scores/probe_'+tag+'.npz',values=V,ids=ids,readers=readers,models=MODELS,conditions=CONDS)
    print('saved',tag,V.shape,'means',np.nanmean(V[0],axis=1).mean(0).round(6))

def bsds():
    Z={t:dict(np.load('results/scores/bsds_'+t+'.npz'))for t in ['color','gray']};ids=Z['color']['ids'];Y={t:np.full_like(z['values'][:4],np.nan)for t,z in Z.items()};F=[[file('bsds',m,s)for s in SEEDS]for m in EXTRA]
    for i,k in enumerate(ids):
        gr=np.load('cache/bsds/'+k+'.npz');shape=gr['x'].shape[:2];P=[]
        for row in F:
            y=np.stack([f[k]for f in row]).astype('f');P.append([edge(response(p),shape,.04) for p in [y.mean(0),*y]])
        D=np.stack([[dist(p)for p in model] for model in P]);E=np.array(P,dtype=bool)
        for t,z in Z.items():
            assert z['ids'][i]==k;Y[t][:,i,:,:4]=z['values'][[0,3,4,5],i,:,:4]
            for ref,label in zip(gr[t],gr['r_'+t]):
                l=z['readers'].tolist().index(label);rd=dist(ref.astype('uint8'));p=np.sum(E&(rd<=3.00001),axis=(-1,-2))/E.sum((-1,-2));r=np.mean((D<=3.00001)[:,:,ref.astype(bool)],axis=-1);Y[t][:,i,l,4:]=(2*p*r/np.maximum(p+r,1e-16)).T
        if i%20==0:print('edge probes',i)
    for t,z in Z.items():archive(t,Y[t],ids,z['readers'])

def pap():
    # Evaluate all six models anew from individual fold predictions and binary reference masks.
    z=np.load('cache/pap/all.npz');ids,fold=z['ids'],z['fold'];yy=z['y'].transpose(0,1,4,2,3);R=np.packbits(yy.reshape(488,2,2,-1),axis=-1);del yy
    X=np.empty((488,6,2,320*320//8),np.uint8);V=np.empty((4,488,2,2,6));r_area=count(R)
    for m,name in enumerate(MODELS):
        seen=np.zeros(len(ids),int)
        for f in range(4):
            ix=np.flatnonzero(fold==f);seen[ix]+=1;data=[]
            for seed in SEEDS:
                with file('pap',name,seed,f) as p:assert np.array_equal(p['ids'],ids[ix]);data.append(p['probs'])
            prob=np.stack(data);means=prob.mean(0,dtype=np.float32)
            for h,p in enumerate([means,*prob]):
                W=np.packbits((p>=.5).reshape(len(ix),2,-1),axis=-1);V[h,ix,:,:,m]=dice(count(W)[:,None],r_area[ix],count(W[:,None]&R[ix]))
                if h==0:X[ix,m]=W
        assert (seen==1).all();print('PAPILA',name,'done')
    v=((V[:,0::2]+V[:,1::2])/2).transpose(0,3,1,2,4);base=np.load('results/scores/pap.npz');assert np.array_equal(ids,base['eye_ids']);assert np.max(abs(v[:,:,:,:,:4]-base['values'][:4]))<1.e-12
    for t,label in enumerate(['disc','cup']):archive(label,v[:,t],base['ids'],['0','1'])
    # Reconstruct the public intervals for the new pairs without using other competitors.
    meta=[];out=[];proxy=[];area=count(X);ca=count(R[:,0]&R[:,1]);pred_ref=np.stack([count(X&R[:,j,None]) for j in range(2)],axis=1)
    for t,label in enumerate(['disc','cup']):
        for a,b in NEW:
            A=area[:,a,t];B=area[:,b,t];C=X[:,a,t]&X[:,b,t];ab=count(C);inter=np.empty((3,2,488,2));inter[0,0]=-envelope(B,A,ab)[:,None];inter[0,1]=envelope(A,B,ab)[:,None]
            for j in (0,1):
                args=(A,B,ab,r_area[:,1-j,t],320*320);info=(r_area[:,j,t],pred_ref[:,j,a,t],pred_ref[:,j,b,t],count(C&R[:,j,t]),ca[:,t]);inter[1,:,:,j]=np.stack(both(*args));inter[2,:,:,j]=np.stack(both(*args,info))
            d=V[0,:,:,t,a]-V[0,:,:,t,b];assert np.all(inter[:,0]<=d[:,::-1]+1e-10) and np.all(inter[:,1]>=d[:,::-1]-1e-10)
            meta.append((t,a,b));out.append((inter[:,:,0::2]+inter[:,:,1::2])/2);proxy.append((1.-dice(A,B,ab)).reshape(244,2).mean(1))
    np.savez_compressed('results/scores/probe_summary.npz',cases=meta,inter=out,proxy=proxy)

def ima():
    z=np.load(SCORE);rows,ix=panel(z,'primary');Y=z['values'][:4,ix];V=np.full((*Y.shape[:-1],6),np.nan);V[:,:,:,:4]=Y;V[:,ix<0]=np.nan;test=np.load('cache/ima/test.npz');assert np.array_equal(test['ids'],z['ids']);R=packed(test['y']);area=count(R);items=test['item']
    for j,m in enumerate(EXTRA):
        mean=np.zeros((len(test['ids']),160,160),np.float32);pred=[]
        for seed in SEEDS:
            with file('ima',m,seed)as f:
                assert np.array_equal(f['ids'],z['ids']);x=f['probs'];mean+=x;pred.append(packed(x>=.5));del x
        for h,X in enumerate([packed((mean/3)>=.5),*pred]):
            d=dice(count(X)[items],area,count(R&X[items]));V[h,:,:,4+j]=np.where(ix>=0,d[ix],np.nan)
        del mean,pred;print('IMA++',m,'done')
    archive('ima',V,z['ids'][rows],z['readers'])

def panels():
    data=np.load('results/scores/probe_summary.npz');Z=[np.load('results/scores/probe_'+tag+'.npz')['values'][0] for tag in ('disc','cup')]
    for (t,a,b),proxy,inter in zip(data['cases'],data['proxy'],data['inter']):
        yield dict(dataset='probe',site='all',target=('disc','cup')[t],a=MODELS[a],b=MODELS[b]),Z[t][:,:,a]-Z[t][:,:,b],proxy,inter

def queries():
    result=[];ws={};counter=0
    for key,d,model_dis,inter in panels():
        for s in range(45001,45017):
            rows,record=study(key,d,model_dis,inter,s,True,counter);result.extend(rows);ws[str(counter)+'_orders'],ws[str(counter)+'_proofs']=record;counter+=1
        print(key['target'],key['a'],key['b'],counter)
    assert counter==288 and len(result)==1728;save('probe_queries',result);np.savez_compressed('results/witnesses/probe_queries.npz',policies=POLICIES,tiers=TIERS,margins=MARGINS,**ws)
    from summary_queries import main
    main('probe','queries')

def audit():
    rows=[];wins=[];quality=[];started=time.perf_counter()
    for tag in ['color','gray','disc','cup','ima']:
        z=np.load('results/scores/probe_'+tag+'.npz');V=z['values'];n=len(z['ids']);I=np.arange(n);mask=np.isfinite(V[0,:,:,0]);ws={};two=tag in ('disc','cup')
        for h,cond in enumerate(CONDS):
            for m,name in enumerate(MODELS):
                s=np.nanmean(V[h,:,:,m],axis=1);quality.append(dict(panel=tag,condition=cond,model=name,n=n,mean=s.mean(),median=np.median(s),sd=s.std(ddof=1)))
        for rep in range(1 if two else 32):
            seed=(45001 if two else 20261212)+rep
            if two:o=nominal(n,seed);q=np.bincount(o)
            else:o,q=sample_nom(mask,seed)
            ws[f'o_{rep}']=o;ws[f'q_{rep}']=q
            if rep==0:
                for m,name in enumerate(MODELS):
                    lead,a,bound,status=possible_winner(V[0],q,m,45);wins.append(dict(panel=tag,model=name,n=n,status=status,best_feasible=lead,upper=bound,strict=int(lead>TOL),excluded=int(bound<-TOL)))
                    if a is not None:ws[f'winner_{m}']=a
            for h,cond in enumerate(CONDS):
                if h and rep:continue
                for a,b in PAIRS:
                    data,lo,hi=compare(V[h],o,q,a,b);rows.append(dict(panel=tag,n=n,seed=seed,a=MODELS[a],b=MODELS[b],group='original' if b<4 else ('cross' if a<4 else 'probe'),condition=cond,**data));idx=f'{rep}_{h}_{a}_{b}';ws['lo_'+idx]=lo.astype(np.int16);ws['hi_'+idx]=hi.astype(np.int16)
        np.savez_compressed('results/witnesses/probe_'+tag+'.npz',**ws);print(tag,'rows',len(rows),'seconds',round(time.perf_counter()-started,1))
        for group in ['original','cross','probe']:
            sub=[r for r in rows if r['panel']==tag and r['condition']=='main' and r['group']==group];print(tag,group,len(sub),sum(r['reverse']for r in sub),sum(r['both_001']for r in sub))
        save('probe_all',rows);save('probe_quality',quality);save('probe_winners',wins)
    assert len(rows)==1695 and len(wins)==30 and len(quality)==120
if __name__=='__main__':
    for job in sys.argv[1:] or ['bsds','pap','ima','audit','queries']:globals()[job]()

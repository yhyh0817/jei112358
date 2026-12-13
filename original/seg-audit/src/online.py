"""Masked-reference replay. Retrospective oracle, public inputs, and adaptive choices are separated."""
import itertools,time,sys,math
from pathlib import Path
import numpy as np
from certificate import loss_fast,exchange,proof_frontier,min_flip,TOL
from positive import signs
from geometry import envelope
from summary_bounds import both
from common import save,dump

TIERS=('none','area','area_overlap'); MARGINS=(0.,.001)
POLICIES=('random','model_disagreement','absolute_nominal','potential','signed_nominal','quota_pair','active_quota')

def nominal(n,seed):return np.random.default_rng(seed).permutation(np.arange(n)%2)

def pap_panels():
    z=dict(np.load('results/scores/pap.npz'));v=z['values'][0];cc=np.load('results/scores/pap_counts.npz')['intervals'];m=z['models'];n=v.shape[1]
    for t,label in enumerate(z['targets']):
        for j,(a,b) in enumerate(z['pairs']):
            d=v[t,:,:,a]-v[t,:,:,b];interval=np.empty((3,2,n,2));interval[0,0]=z['lower'][:,t,j,None];interval[0,1]=z['upper'][:,t,j,None];interval[1:]=cc[:,:,:,t,j,:]
            yield dict(dataset='pap',site='all',target=label,a=m[a],b=m[b]),d,z['model_dis'][:,t,j],interval

def riga_panels():
    z=dict(np.load('results/scores/riga.npz'));count=dict(np.load('results/scores/riga_counts.npz'));assert np.array_equal(z['ids'],count['ids']);site=z['site']
    for t,label in enumerate(['disc','cup']):
        for st in sorted(set(site)):
            idx=np.where(site==st)[0];N=count['pixels'][idx];Y=z['dice'][t,idx];A=z['area'][t,idx];C=z['overlap'][t,idx];D=count['triple'][t,idx];n=len(idx)
            for a,b in itertools.combinations(range(6),2):
                rr=[r for r in range(6) if r not in (a,b)][:2];d=(Y[:,a]-Y[:,b])[:,rr];interval=np.empty((3,2,n,2));ac=A[:,a];bc=A[:,b];ab=C[:,a,b]
                interval[0,0]=-envelope(bc,ac,ab)[:,None];interval[0,1]=envelope(ac,bc,ab)[:,None]
                for j,r in enumerate(rr):
                    alt=rr[1-j];args=(ac,bc,ab,A[:,alt],N);summary=(A[:,r],C[:,a,r],C[:,b,r],D[:,a,b,r],C[:,r,alt])
                    interval[1,:,:,j]=np.stack(both(*args));interval[2,:,:,j]=np.stack(both(*args,summary))
                yield dict(dataset='riga',site=st,target=label,a=str(a+1),b=str(b+1),refs='-'.join(str(k+1) for k in rr)),d,1-Y[:,a,b],interval

def ordered(u,s,tie):
    """Blind order, challenge the most adverse potential pairs together."""
    a,b=[ix[np.lexsort((tie[ix],-u[ix]))] for ix in (np.flatnonzero(s>0),np.flatnonzero(s<0))];k=min(len(a),len(b));first=np.where(u[a[:k]]>=u[b[:k]],a[:k],b[:k]);second=a[:k]+b[:k]-first
    return np.r_[np.stack([first,second],axis=-1).ravel(),a[k:],b[k:]]

def adverse_order(u,s,tie):
    """Coroutine. Receive realized values only in response to a specific paid query.
    Query one unresolved switch in the optimistic adverse assignment, giving
    priority to its best individual paired contribution, accounting for known partners.
    """
    n=len(s);known=np.zeros(n,bool);v=u.copy();ids=[np.flatnonzero(s==side) for side in (1,-1)];k=min(map(len,ids))
    for _ in range(n):
        a,b=[ix[np.lexsort((tie[ix],-v[ix]))[:k]] for ix in ids]
        pair=v[a]+v[b];unknown=~known[a]|~known[b];pos=np.flatnonzero(unknown&(pair>0))
        if not len(pos):return
        j=pos[0];left,right=a[j],b[j]
        if known[left]:i=right
        elif known[right]:i=left
        else:i=left if (v[left],-tie[left])>=(v[right],-tie[right]) else right
        assert not known[i];seen=yield int(i);assert seen<=u[i]+1e-9;v[i]=seen;known[i]=True

def lower_value(g,known,s,l=None):
    if l is None:
        ix=np.flatnonzero(known);return loss_fast(g[ix],s[ix]) if len(ix) else 0.
    return loss_fast(np.where(known,g,l),s)

def first_decision(order,g,u,s,target,l=None):
    # Prefix decision is monotone. Random-access replay is equivalent to a sequential scan.
    n=len(g);rank=np.empty(n,int);rank[order]=np.arange(n)
    def state(k):
        known=rank<k
        if lower_value(g,known,s,l)>target:return 1
        if loss_fast(np.where(known,g,u),s)<=target:return -1
        return 0
    if (out:=state(0)):return 0,out
    a=0;b=n
    while b-a>1:
        j=(a+b)//2
        if state(j):b=j
        else:a=j
    val=state(b);assert val!=0
    return b,val

def adaptive(g,u,s,tie,thresholds):
    # Generate one adaptive route for both decision thresholds. No future observation
    # can affect an earlier prefix. Stop after every target has actually been decided.
    n=len(s);idx=[];known=np.zeros(n,bool);gen=adverse_order(u,s,tie);used=0;ans={};v=np.empty(n)
    for j in range(n+1):
        lo=lower_value(v,known,s);hi=loss_fast(np.where(known,v,u),s)
        for h,x in enumerate(thresholds):
            if h not in ans and (lo>x or hi<=x):ans[h]=(j,1 if lo>x else -1)
        if len(ans)==len(thresholds):break
        try:i=next(gen) if j==0 else gen.send(v[idx[-1]])
        except StopIteration as error:raise AssertionError((j,lo,hi,thresholds)) from error
        assert not known[i];known[i]=True;v[i]=g[i];idx.append(i)
    assert len(ans)==len(thresholds)
    return ans,np.array(idx,int)

def offline(g,l,u,s,thresholds,flip,explicit):
    rows=[];inc=np.flatnonzero(flip);sol=signs(g,l,s,thresholds[inc]) if len(inc) else []
    if not all(flip):curve,t,order=proof_frontier(g,u,s)
    for j,x in enumerate(thresholds):
        if flip[j]:
            paid,sw,val=sol[np.searchsorted(inc,j)];ids=explicit[j];assert len(paid)<=len(ids) and val>x-1e-9 and g[ids].sum()>x-1e-9
            rows.append((ids,paid,sw,val,float('nan')))
        else:
            k=np.flatnonzero(curve<=x)[0];ids=order[k,:k];sel=np.zeros(len(s),bool);sel[ids]=True;val=exchange(np.where(sel,g,u),s);assert val<=x+1e-9
            rows.append((ids,ids,np.empty(0,int),val,t[k]))
    return rows

def study(key,d,proxy,inter,seed,archive,uid):
    n=len(d);I=np.arange(n);nom=nominal(n,seed);s=1-2*nom;z=d[I,nom];direction=1 if z.sum()>=0 else -1;x=z*direction;g=x-direction*d[I,1-nom];total=x.sum();assert total/n>TOL,(key,seed)
    cut=total+n*(np.array(MARGINS)+TOL);flip=exchange(g,s)>cut;explicit=[min_flip(g,s,v) for v in cut];tie=np.random.default_rng(879317+seed).permutation(n)
    assert np.array_equal([v is not None for v in explicit],flip)
    assert np.all(inter[1:,0]>=inter[:-1,0]-1e-11) and np.all(inter[1:,1]<=inter[:-1,1]+1e-11)
    assert np.all(inter[:,0]<=d[:,::-1]+1e-10) and np.all(d[:,::-1]<=inter[:,1]+1e-10)
    base=dict(**key,case=uid,n=n,seed=seed,direction=direction,nominal=total/n,opposite=(exchange(g,s)-total)/n);rows=[];first=None;old=None;ordlist=[];prooflist=[]
    rank=lambda a:np.lexsort((tie,-a));sign=1 if direction>0 else 0
    for h,tier in enumerate(TIERS):
        l=x-direction*inter[h,sign,I,nom];u=x-direction*inter[h,1-sign,I,nom];assert (g>=l-1e-10).all() and (g<=u+1e-10).all()
        res=offline(g,l,u,s,cut,flip,explicit);costs=np.array([(len(a),len(b)) for a,b,_,_,_ in res]);assert old is None or np.all(old>=costs);old=costs
        orders={'random':np.argsort(tie),'model_disagreement':rank(proxy),'absolute_nominal':rank(abs(x)),'potential':rank(u),'signed_nominal':rank(x),'quota_pair':ordered(u,s,tie)}
        active,route=adaptive(g,u,s,tie,cut);orders['active_quota']=np.r_[route,np.setdiff1d(I,route)];assert all(np.array_equal(np.sort(ix),I) for ix in orders.values())
        if archive:ordlist.append(np.stack(list(orders.values())).astype(np.int16))
        for j,v in enumerate(cut):
            a,b,sw,val,price=res[j];r=dict(**base,tier=tier,margin=MARGINS[j],flip=int(flip[j]),strict_min=len(a),sign_min=len(b),locked_gain=val/n,dual_price=price,public_lower=exchange(l,s)/n,public_upper=exchange(u,s)/n,mean_width=(u-l).mean())
            if archive:
                Z=np.zeros((3,n),bool);Z[0,a]=True;Z[1,b]=True;Z[2,sw]=True;prooflist.append(np.packbits(Z,axis=1))
            for name,o in orders.items():
                k,verdict=first_decision(o,g,u,s,v);assert k>=len(a) and (verdict==1)==bool(flip[j]);r[name]=k
                if name=='active_quota':assert (k,verdict)==active[j]
                if name in ('potential','quota_pair','active_quota','random'):
                    q,sign_verdict=first_decision(o,g,u,s,v,l);assert len(b)<=q<=k and verdict==sign_verdict;r['sign_'+name]=q
            rows.append(r)
    return rows,(np.stack(ordlist),np.stack(prooflist)) if archive else None

def run(family,test=False):
    panels=pap_panels if family=='pap' else riga_panels;reps=128 if family=='pap' else 8;start=time.perf_counter();output=[];witness={};ct=0
    for j,(key,d,proxy,bounds) in enumerate(panels()):
        if test and j not in (0,15,30,45,60,75):continue
        for seed in range(45001,45001+(1 if test else reps)):
            rows,w=study(key,d,proxy,bounds,seed,True,ct);output.extend(rows);witness[str(ct)+'_orders'],witness[str(ct)+'_proofs']=w;ct+=1
        if j%5==0 or family=='pap':print(family,ct,len(output),key['target'],key['site'],'s',round(time.perf_counter()-start,2))
    if not test:
        save(family+'_queries',output);np.savez_compressed('results/witnesses/'+family+'_queries.npz',policies=POLICIES,tiers=TIERS,margins=MARGINS,**witness)
    for tier in TIERS:
        for flip in (0,1):
            items=[r for r in output if r['tier']==tier and r['flip']==flip and r['margin']==0]
            if not items:continue
            print(tier,flip,len(items),{p:round(float(np.median([r[p]/r['n'] for r in items])),4) for p in ('strict_min','sign_min',*POLICIES)})
    print('DONE',family,len(output),round(time.perf_counter()-start,2))
if __name__=='__main__':run(sys.argv[1],'--test' in sys.argv)


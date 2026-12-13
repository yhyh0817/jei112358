"""Held-out PAPILA rank audit. Fixed unit is the person, never the eye."""
import itertools,time,sys,collections
from pathlib import Path
import numpy as np
from certificate import endpoints,dual_bound,spread,assignment,exchange,TOL
from bsds_audit import possible_winner
from common import save,dump
MARGINS=(.001,.002,.005,.01)

def balanced(d,k):
    n=len(d);delta=d[:,0]-d[:,1];rank=np.argsort(delta,kind='stable');base=d[:,1].sum();a=np.ones(n,int);b=a.copy();a[rank[:k]]=0;b[rank[::-1][:k]]=0
    return d[np.arange(n),a].sum(),d[np.arange(n),b].sum(),a,b

def group_bounds(d,groups,quota):
    ids=np.arange(len(d));a=np.empty(len(d),int);b=a.copy()
    for j,k in enumerate(quota):
        sel=ids[groups==j];_,_,a[sel],b[sel]=balanced(d[sel],k)
        assert sum(a[sel]==0)==k and sum(b[sel]==0)==k
    return d[ids,a].mean(),d[ids,b].mean(),a,b

def indicator(lo,hi):
    return dict(reverse=int(lo<-TOL and hi>TOL),**{('both_%03d'%round(c*1000)):int(lo< -c and hi>c) for c in MARGINS})

def simulated(n,b=100000,seed=140015):
    assert n%2==0;gen=np.random.default_rng(seed);v=[];w=[]
    for st in range(0,b,1000):
        r=min(b-st,1000);a=np.full((r,n),-1,np.int8);selected=np.argpartition(gen.random((r,n)),n//2-1,axis=1)[:,:n//2];np.put_along_axis(a,selected,1,axis=1);v.append(a);w.append(gen.integers(0,2,size=(r,n),dtype=np.int8)*2-1)
    z=np.concatenate(v);assert (z.sum(1)==0).all();return z,np.concatenate(w)

def summarize_mc(runs,sign):
    p=(runs*sign< -TOL).mean();return dict(p_opposite=p,mc_se=np.sqrt(p*(1-p)/len(runs)),p_positive=np.mean(runs>TOL),p_negative=np.mean(runs< -TOL),min_sample=runs.min(),max_sample=runs.max(),sample_sd=runs.std(),q025=np.quantile(runs,.025),q975=np.quantile(runs,.975))

def main():
    z=dict(np.load('results/scores/pap.npz'));v=z['values'];n=len(z['ids']);assert v.shape==(10,2,244,2,4) and n==244
    i=np.arange(n);q=[122,122];names=z['models'];groups=z['fold'];main=[];allrows=[];stress=[];bootrows=[];win=[];witness={};mcrows=[];corr=[];t0=time.perf_counter()
    perm,blind=simulated(n);boot=np.random.default_rng(257623).integers(0,n,size=(5000,n),dtype=np.int32);pair_groups=np.random.default_rng(121214).permutation(n)//2
    witness['bootstrap']=boot;witness['mc_balanced']=np.packbits(perm>0,axis=1);witness['mc_independent']=np.packbits(blind>0,axis=1);witness['pair_groups']=pair_groups
    for t,label in enumerate(z['targets']):
        for cc,cond in enumerate(z['conditions']):
            vals=v[cc,t];X=vals[:,:,z['pairs'][:,0]]-vals[:,:,z['pairs'][:,1]];h=(X[:,0]-X[:,1])/2;mid=X.mean((0,1));radius=spread(h,axis=0)/n
            if not cc:
                draws=[(a.astype(float)@h)/n+mid for a in [perm,blind]]
                witness[f'mc_{t}']=np.stack(draws)
                for k,m in enumerate(names):
                    val,ass,bound,status=possible_winner(vals,q,k,90);assert ass is not None
                    witness[f'winner_{t}_{k}']=ass;win.append(dict(target=label,model=m,lead=val,upper=bound,status=status,strict=int(val>TOL),excluded=int(bound<-TOL)))
                print(label,'means',vals.mean((0,1)).round(6),'winner_gaps',[(a['model'],round(a['lead'],5)) for a in win if a['target']==label])
            for j,(a,b) in enumerate(z['pairs']):
                d=X[:,:,j];key=dict(target=label,condition=cond,a=names[a],b=names[b]);mu=mid[j];r=radius[j];l,u,x,y=balanced(d,n//2);lo=l/n;hi=u/n
                assert abs(lo-mu+r)<1e-10 and abs(hi-mu-r)<1e-10 and np.all(np.bincount(x)==q) and np.all(np.bincount(y)==q)
                witness[f'lo_{cc}_{t}_{j}']=x;witness[f'hi_{cc}_{t}_{j}']=y;R=d.mean(0);unanimous=int(R.min()>TOL or R.max()<-TOL);f0=d.min(1).mean();f1=d.max(1).mean();p0=(vals[:,:,a].min(1)-vals[:,:,b].max(1)).mean();p1=(vals[:,:,a].max(1)-vals[:,:,b].min(1)).mean()
                assert p0-1e-10<=f0<=lo+1e-10 and hi-1e-10<=f1<=p1+1e-10
                additive=d.mean(1)[:,None]+R[None,:]-mu;ad_lo,ad_hi,*_=balanced(additive,n//2);assert abs(ad_lo-ad_hi)<1e-10
                row=dict(**key,mean=mu,reader1=R[0],reader2=R[1],unanimous=unanimous,low=lo,high=hi,width=2*r,reverse_lead=-lo if mu>0 else hi,free_low=f0,free_high=f1,unpaired_low=p0,unpaired_high=p1,**indicator(lo,hi));row['unanimous_flip']=unanimous*row['reverse'];allrows.append(row)
                if cc:continue
                xl,xu,xx,xy=endpoints(d,q);assert abs(xl-l)<1e-8 and abs(xu-u)<1e-8;dual_bound(d,x);dual_bound(d,y,True)
                db=d[boot];hh=h[:,j][boot];means=db.mean((1,2));rr=spread(hh,axis=1)/n;lb=means-rr;ub=means+rr;vote=db.mean(1);credible=(lb<-TOL)&(ub>TOL);unam=(vote.min(1)>TOL)|(vote.max(1)<-TOL)
                witness[f'boot_{t}_{j}']=np.stack([means,lb,ub]);brow=dict(**key,reps=len(boot),flip_fraction=credible.mean(),unanimous_flip_fraction=(unam&credible).mean(),both_001_fraction=((lb<-.001)&(ub>.001)).mean())
                for what,vector in [('mean',means),('lower',lb),('upper',ub),('width',2*rr)]:brow[what+'_025'],brow[what+'_975']=np.quantile(vector,[.025,.975])
                bootrows.append(brow)
                for mode,values in zip(('balanced','independent'),draws):
                    vj=values[:,j];s=summarize_mc(vj,np.sign(mu));mcrows.append(dict(**key,mode=mode,N=len(vj),**s))
                    if mode=='balanced':
                        assert lo-TOL<=vj.min()<=vj.max()<=hi+TOL
                        row['mc_opposite']=s['p_opposite'];row['bootstrap_flip']=brow['flip_fraction'];row['mc_sd_theory']=np.sqrt(((h[:,j]-h[:,j].mean())**2).sum()/(n*(n-1)))
                for cut in (.75,.85,.90,.95,.98):
                    keep=z['ref_dice'][:,t]>=cut;size=int(keep.sum());Remainder=d[~keep].mean(1).sum();candidates=[balanced(d[keep],k) for k in {size//2,(size+1)//2}];l1=(min(x[0] for x in candidates)+Remainder)/n;h1=(max(x[1]for x in candidates)+Remainder)/n;stress.append(dict(**key,mode='high_agreement',setting=cut,eligible=size,low=l1,high=h1,**indicator(l1,h1)))
                for heavy in itertools.combinations(range(4),2):
                    loads=[30+int(jj in heavy) for jj in range(4)];l1,h1,x1,y1=group_bounds(d,groups,loads);assert lo-TOL<=l1<=h1<=hi+TOL
                    stress.append(dict(**key,mode='fold',setting='-'.join(map(str,loads)),eligible=n,low=l1,high=h1,**indicator(l1,h1)))
                    if heavy==(0,2):witness[f'fold_lo_{t}_{j}']=x1;witness[f'fold_hi_{t}_{j}']=y1
                l1,h1,x1,y1=group_bounds(d,pair_groups,np.ones(n//2,int));assert lo-TOL<=l1<=h1<=hi+TOL;witness[f'pair_lo_{t}_{j}']=x1;witness[f'pair_hi_{t}_{j}']=y1
                stress.append(dict(**key,mode='random_pairs',setting='121214',eligible=n,low=l1,high=h1,**indicator(l1,h1)))
                for k in range(4):
                    dx=d[groups==k];z1=balanced(dx,30);z2=balanced(dx,31);l1=min(z1[0],z2[0])/len(dx);h1=max(z1[1],z2[1])/len(dx)
                    stress.append(dict(**key,mode='single_fold',setting=k,eligible=len(dx),low=l1,high=h1,**indicator(l1,h1)))
                main.append(row);print(names[a],names[b],round(mu,6),np.round(R,6),round(lo,6),round(hi,6),'bal',row['mc_opposite'],'boot',row['bootstrap_flip'])
    for name,rows in [('pap_primary',main),('pap_all',allrows),('pap_stress',stress),('pap_bootstrap',bootrows),('pap_random',mcrows),('pap_winners',win)]:save(name,rows)
    np.savez_compressed('results/witnesses/pap.npz',**witness);print('end',time.perf_counter()-t0)
if __name__=='__main__':main()

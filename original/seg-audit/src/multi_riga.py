"""Four-label challenge, with fees per revealed slot. Also compare an independent three-reader algorithm."""
from common import save,dump
from certificate import endpoints,dual_bound,assignment,proof_multi,flip_multi
from structure import decompose
from riga import make_nom
from summary_bounds import both
from geometry import envelope
from pathlib import Path
import itertools,numpy as np,time,sys,collections

def panels():
    z=dict(np.load('results/scores/riga.npz'));d=dict(np.load('results/scores/riga_counts.npz'));site=z['site'];dates=make_nom(site,4)
    for t,obj in enumerate(('disc','cup')):
        for st in sorted(set(site)):
            ix=np.flatnonzero(site==st);N=d['pixels'][ix];Y=z['dice'][t,ix];A=z['area'][t,ix];C=z['overlap'][t,ix];D=d['triple'][t,ix];n=len(ix);idx=np.arange(n);nom=dates[ix]
            for a,b in itertools.combinations(range(6),2):
                refs=np.array([j for j in range(6) if j not in (a,b)]);rr=refs[nom];v=(Y[:,a]-Y[:,b])[:,refs];sign=1 if v[idx,nom].sum()>0 else -1;v*=sign;T=v[idx,nom].sum();assert T>1e-7
                w=v[idx,nom,None];g=w-v;lo,hi=(a,b) if sign==1 else (b,a);u=np.repeat(w+envelope(A[:,hi],A[:,lo],C[:,lo,hi])[:,None],4,axis=1);sf=np.zeros_like(u)
                for j,r in enumerate(refs):
                    bot,_=both(A[:,lo],A[:,hi],C[:,lo,hi],A[:,r],N,(A[idx,rr],C[idx,lo,rr],C[idx,hi,rr],D[idx,lo,hi,rr],C[idx,rr,r]));sf[:,j]=w[:,0]-bot
                u[idx,nom]=sf[idx,nom]=0;assert (sf>=g-1e-10).all() and (sf<=u+1e-10).all()
                yield dict(site=st,target=obj,n=n,a=a+1,b=b+1,direction=sign,nominal=T/n),g,u,sf,nom,T

def task():
    t0=time.perf_counter();p=Path('results/witnesses/riga_four.npz');rows=[];output={};status=collections.Counter()
    for case,(key,g,u,sf,nom,T) in enumerate(panels()):
        n=len(nom);idx=np.arange(n);q=np.bincount(nom,minlength=4);actual,y=assignment(g,q,True);dual_bound(g,y,True);output[f'worst_{case}']=y;output[f'nom_{case}']=nom
        for h,margin in enumerate((0.,.01 if key['target']=='disc' else .03)):
            target=T+n*margin;flip=actual>target;data=dict(**key,case=case,margin=margin,opposite=(actual-T)/n,flip=int(flip),alternate_slots=3*n);assert abs(target-actual)>1e-7
            if flip:
                clock=time.perf_counter();a,res=flip_multi(g,nom,target,time_limit=15);elapsed=time.perf_counter()-clock;lower=res.mip_dual_bound
                if a is None:a=y.copy()
                assert np.array_equal(np.bincount(a,minlength=4),q) and g[idx,a].sum()>target;upper=int((a!=nom).sum());value=(g[idx,a].sum()-T)/n;output[f'flip_{case}_{h}']=a
                L=0 if lower is None or not np.isfinite(lower) else int(np.ceil(lower-1e-6));assert L<=upper
                rows.append(dict(**data,tier='actual',kind='witness',lower=L,upper=upper,exact=int(L==upper),status=res.status,achieved=value,seconds=elapsed));status[('witness',res.status)]+=1
            else:
                for name,optimism in [('none',u),('area_overlap',sf)]:
                    clock=time.perf_counter();baseline,_=assignment(optimism,q,True);sol,res=proof_multi(g,optimism,nom,target,time_limit=15);elapsed=time.perf_counter()-clock;lower=res.mip_dual_bound
                    if sol is None:
                        paid=np.arange(4)[None,:]!=nom[:,None];value=actual
                    else:paid,value=sol
                    upper=int(paid.sum());L=0 if lower is None or not np.isfinite(lower) else int(np.ceil(lower-1e-6));assert L<=upper
                    revealed=np.where(paid,g,optimism);xx,sel=assignment(revealed,q,True);dual_bound(revealed,sel,True);assert xx<=target+2e-7 and abs(value-xx)<1e-8
                    output[f'proof_{case}_{h}_{name}']=paid;output[f'replay_{case}_{h}_{name}']=sel
                    rows.append(dict(**data,tier=name,kind='exclusion',lower=L,upper=upper,exact=int(L==upper),status=res.status,achieved=(value-T)/n,optimistic=(baseline-T)/n,seconds=elapsed));status[('exclusion',res.status)]+=1
        if case%3==2:
            print(case+1,len(rows),round(time.perf_counter()-t0,2),status);save('riga_four',rows);np.savez_compressed(p,**output)
    print('four completed',len(rows),sum(r['exact'] for r in rows),status)

def three():
    z=dict(np.load('results/scores/riga.npz'));sites=z['site'];rows=[];curves={};t0=time.perf_counter()
    for t,site,k in itertools.product(range(2),sorted(set(sites)),(10,16,24)):
        idx=np.random.default_rng(612338).permutation(np.flatnonzero(sites==site))[:k];ii=np.arange(k);nom=np.random.default_rng(612339).permutation(ii%3);a,b=0,1;v=(z['dice'][t,idx,a]-z['dice'][t,idx,b])[:,2:5];g=v[ii,nom,None]-v;A=z['area'][t,idx];C=z['overlap'][t,idx];u=np.repeat(v[ii,nom,None]+envelope(A[:,b],A[:,a],C[:,a,b])[:,None],3,1);u[ii,nom]=0;start=time.perf_counter();curve,blocks,legal=decompose(g,u,nom);duration=time.perf_counter()-start;assert len(blocks)==1 and legal.all()
        assert abs(assignment(g,np.bincount(nom),True)[0]-curve[-1])<1e-8
        curves[f'{t}_{site}_{k}']=curve
        for f in (.15,.5,.85):
            target=(1-f)*curve[0]+f*curve[-1];fee=np.flatnonzero(curve<=target)[0];start=time.perf_counter();sol,res=proof_multi(g,u,nom,target,time_limit=15);milp_s=time.perf_counter()-start;assert res.status==0 and sol[0].sum()==fee
            rows.append(dict(target_name=['disc','cup'][t],site=site,n=k,price_vertices=blocks[0][2],fraction=f,threshold=target,dp_fee=fee,milp_fee=sol[0].sum(),dp_curve_seconds=duration,milp_one_seconds=milp_s,status=res.status))
        print('match',site,t,k,blocks[0][2],round(duration,4),round(time.perf_counter()-t0,1));save('riga_three',rows)
    np.savez_compressed('results/witnesses/riga_three.npz',**curves)
if __name__=='__main__':
    for name in sys.argv[1:]:{'three':three,'four':task}[name]()

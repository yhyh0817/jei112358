"""Transfer of certificate solver to genuine sparse panels. Supplementary after RIGA."""
from pathlib import Path
import sys,time,itertools,collections
import numpy as np
sys.path.insert(0,str(Path('tests').resolve()))
from common import save,read
from certificate import assignment,dual_bound,sample_nom,flip_multi
from box import solve
from verify_boxes import check

def select_four(mask):
    best=None
    for js in itertools.combinations(range(mask.shape[1]),4):
        k=mask[:,js].sum(1);new=((k>=2).sum(),np.maximum(k-1,0).sum(),js)
        if best is None or new>best:best=new
    return np.array(best[2])

def sources(task):
    if task=='bsds':
        for tag in ['color','gray']:
            z=dict(np.load('results/scores/bsds_'+tag+'.npz'));v=z['values'][0,:,:,:4];s=select_four(np.isfinite(v[:,:,0]));assert tuple(s)=={'color':(3,5,7,13),'gray':(4,5,6,12)}[tag];rows=np.flatnonzero(np.isfinite(v[:,s,0]).sum(1)>=2);x=v[rows][:,s]
            yield tag,rows,s,x,z['models'][:4],z['readers'][s],None
    if task=='ima':
        from ima_eval import four_panel
        yield four_panel()

def cases(task):
    counter=0
    for tag,rows,cols,x,names,readers,env in sources(task):
        mask=np.isfinite(x[:,:,0]);n=len(rows);ii=np.arange(n);m=int(mask.sum()-n)
        for seed in range(20261212,20261216):
            nom,q=sample_nom(mask,seed);assert q.min()>0
            for pair,(a,b) in enumerate(itertools.combinations(range(4),2)):
                d=x[:,:,a]-x[:,:,b];z=d[ii,nom];sign=1 if z.sum()>0 else -1;assert abs(z.sum())>1e-8;T=abs(z.sum());g=sign*(z[:,None]-d);G,y=assignment(g,q,True);dual_bound(g,y,True)
                bounds={'none':np.full_like(g,-1.)}
                if env is not None:bounds=env(nom,pair,sign)
                for name,bottom in bounds.items():
                    u=np.where(mask,sign*z[:,None]-bottom,np.nan);u[ii,nom]=0;assert np.nanmax(g-u)<1e-9
                    U,yu=assignment(u,q,True);dual_bound(u,yu,True);assert U>G+1e-6
                    desc=dict(case=counter,dataset=task,mode=tag,readers='-'.join(readers),seed=seed,a=names[a],b=names[b],tier=name,n=n,slots=m,direction=sign,initial=T/n,opposite=(G-T)/n,unseen=(U-T)/n)
                    yield desc,g,u,nom,T,G,U,rows,cols
                    counter+=1

def certify(desc,g,u,nom,T,limit):
    g0=np.nan_to_num(g,nan=-8.);u0=np.nan_to_num(u,nan=-8.);n=len(nom);q=np.bincount(nom,minlength=4);ii=np.arange(n)
    obs,arr=solve(g0,u0,nom,T,limit=limit);mask=arr['mask']&np.isfinite(g);arr['mask']=mask
    if obs['closed']:assert mask.sum()==obs['upper']
    else:obs['upper']=int(mask.sum())
    value,Y=assignment(np.where(mask,g,u),q,True);assert abs(value-arr['loss'])<1e-7 and value<=T+1e-8
    if obs['closed']:
        cert,proof=solve(g0,u0,nom,T,ub=obs['upper'],limit=limit,record=True);assert cert['closed'];arr['tree']=proof['tree'];r=check({**desc,**obs},g0,u0,nom,T,source=arr);obs.update(proof_nodes=cert['nodes'],proof_seconds=cert['elapsed'],verified=1,replay_corners=r['corners'],prune_gap=r['slack'],fee=obs['upper'])
    else:obs['verified']=0
    return obs,arr

def main(task,start=0,stop=100000,limit=120000,tag='all'):
    t0=time.perf_counter();D=Path('results/witnesses/sparse_'+task);D.mkdir(exist_ok=True);out=[]
    for desc,g,u,nom,T,G,U,rows,cols in cases(task):
        j=desc['case'];n=len(nom);ii=np.arange(n)
        if j<start or j>=stop:continue
        for name,value in [('sign',T),('lead001',T+.001*n),('lead020',T+.02*n),('stress10',.9*G+.1*U),('stress30',.7*G+.3*U),('stress50',.5*G+.5*U)]:
            loc=D/(f'{j}_{name}.npz');base=dict(**desc,screen=name,threshold=value,flip=int(G>value));assert abs(G-value)>1e-8
            if G>value:
                wall=time.perf_counter();x,res=flip_multi(g,nom,value,time_limit=15,eps=1e-8);
                if x is None:x=assignment(g,np.bincount(nom,minlength=4),True)[1]
                assert np.array_equal(np.sort(nom),np.sort(x)) and np.isfinite(g[ii,x]).all() and g[ii,x].sum()>value
                cost=int((x!=nom).sum());lb=0 if res.mip_dual_bound is None or not np.isfinite(res.mip_dual_bound) else int(np.ceil(res.mip_dual_bound-1e-6));assert lb<=cost;data=dict(upper=cost,lower=lb,closed=int(lb==cost),verified=int(lb==cost),fee=cost if lb==cost else '',elapsed=time.perf_counter()-wall);arr=dict(allocation=x)
            else:data,arr=certify(desc,g,u,nom,value,limit)
            out.append(dict(**base,**data));np.savez_compressed(loc,**arr,nom=nom,rows=rows,cols=cols)
        print(task,j,desc['n'],desc['slots'],sum(r['closed'] for r in out),'/',len(out),'time',round(time.perf_counter()-t0,2));save('sparse4_'+task+'_'+tag,out)
    print('end',len(out),sum(r['verified'] for r in out),round(time.perf_counter()-t0,3))
if __name__=='__main__':
    if len(sys.argv)>2:main(sys.argv[1],*map(int,sys.argv[2:5]),sys.argv[5])
    else:main(sys.argv[1])

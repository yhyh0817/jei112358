"""Common response-time clocks for the strongest earlier baseline and price search.
The comparison uses no archived costs prior to timing both methods. See protocol/paired_clock.md.
"""
import os,sys,datetime,time,math,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import read,save,dump
from multi_riga import panels
from sparse_four import cases,check,solve
from scip_compare import optimize
from certificate import assignment,dual_bound
D=Path('results/witnesses/clock');FAMILIES=('riga','bsds','ima');BUDGET=(.1,1.,5.)

def tasks(kind):
    if kind=='riga':
        for k,(meta,g,none,summary,o,H0) in enumerate(panels()):
            H=H0+len(o)*(.01 if meta['target']=='disc' else .03)
            if assignment(g,np.bincount(o,minlength=4),True)[0]>=H:continue
            for tier,u in [('none',none),('area_overlap',summary)]:
                yield dict(family=kind,case=k,tier=tier,screen=meta['target'],n=len(o),slots=len(o)*3),g,u,o,H,300000
    elif kind in ('bsds','ima'):
        for desc,g,u,o,T,G,U,_,_ in cases(kind):
            for screen,H in [('sign',T),('lead001',T+.001*len(o)),('lead020',T+.02*len(o))]:
                if G>H:continue
                assert G<H-1e-8
                yield dict(family=kind,case=desc['case'],tier=desc['tier'],screen=screen,n=len(o),slots=desc['slots']),np.nan_to_num(g,nan=-8.),np.nan_to_num(u,nan=-8.),o,H,120000
    else:raise ValueError(kind)

def via_box(g,u,o,H,lim):
    start=time.perf_counter();res,info=solve(g,u,o,H,limit=lim);numerator=res['upper'];tree_seconds=0.;proof_nodes=0;mask=info['mask']
    if res['closed']:
        proof,extra=solve(g,u,o,H,ub=numerator,limit=lim,record=True)
        assert proof['upper']==numerator;tree_seconds=proof['elapsed'];proof_nodes=proof['nodes']
        if proof['closed']:info['tree']=extra['tree']
    total=time.perf_counter()-start
    return dict(seconds=total,solve_seconds=res['elapsed'],tree_seconds=tree_seconds,nodes=res['nodes'],tree_nodes=proof_nodes,cost=int(mask.sum()),closed=int('tree'in info)),info

def via_scip(g,u,o,H,lim):
    start=time.perf_counter();r,m=optimize(g,u,o,H,sec=6);wall=time.perf_counter()-start
    return dict(seconds=wall,solve_seconds=r['solver_seconds'],status=r['status'],lower=r['lower'],cost=r['upper'],closed=r['exact'],forced=r['forced'],warm=r['warm'],variables=r['variables'],issue=r['issue']),dict(mask=m)

def direct_check(g,u,o,H,mask):
    assert mask.dtype==bool and not np.any(mask[np.arange(len(o)),o]) and not np.any(mask&(g==-8))
    # Independent order of duplicated quota columns relative to the original solve.
    a=np.sort(o)[::-1];x=np.where(mask,g,u);i,j=linear_sum_assignment(-x[:,a]);y=a[j];score=x[i,y].sum();assert np.array_equal(np.sort(y),np.sort(o)) and not (x[i,y]==-8).any()
    dual_bound(x,y,True);assert score<=H+1e-8,(score,H)
    return H-score

def warm():
    rng=np.random.default_rng(103);o=np.tile(np.arange(4),5);g=rng.uniform(-.05,.05,(len(o),4));u=g+rng.uniform(0,.04,g.shape);g[np.arange(len(o)),o]=u[np.arange(len(o)),o]=0
    H=sum(assignment(x,np.bincount(o),True)[0] for x in (g,u))/2
    a,x=via_box(g,u,o,H,20000);b,y=via_scip(g,u,o,H,20000);assert a['closed'] and b['closed'] and a['cost']==b['cost']
    direct_check(g,u,o,H,x['mask']);direct_check(g,u,o,H,y['mask']);check(dict(case=-1,tier='warm',upper=a['cost']),g,u,o,H,x);print('warmup PASS',a['cost'])

def digest(g,u,o,H):
    h=hashlib.sha256()
    for a in (g,u,o,np.array(H)):h.update(a.tobytes())
    return h.hexdigest()

def run(kind):
    assert all(os.environ.get(s)=='1' for s in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'])
    D.mkdir(exist_ok=True,parents=True);warm();rng=np.random.default_rng(140072);items=list(tasks(kind));rows=[];label='clock_'+kind
    if kind=='riga':assert len(items)==80
    if kind=='bsds':assert len(items)==96
    order=rng.permutation(len(items));print(kind,len(items),'paired jobs')
    for h,z in enumerate(order):
        if os.getenv('RESEARCH_DEADLINE'):assert time.time()<datetime.datetime.fromisoformat(os.getenv('RESEARCH_DEADLINE')).timestamp()
        meta,g,u,o,H,lim=items[z];job=f"{kind}_{meta['case']}_{meta['tier']}_{meta['screen']}";path=D/(job+'.npz');meta.update(row=h,job=job,threshold=H,input_hash=digest(g,u,o,H))
        methods=['box','scip'];rng.shuffle(methods);meta['first']=methods[0];res={};outputs={};meta['date']=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
        for k in methods:res[k],outputs[k]={'scip':via_scip,'box':via_box}[k](g,u,o,H,lim)
        for k in methods:
            x=outputs[k];r=res[k];assert r['cost']==x['mask'].sum();r['margin']=direct_check(g,u,o,H,x['mask'])
            if k=='box':
                ts=time.perf_counter()
                if r['closed']:
                    c=check(dict(**meta,upper=r['cost']),g,u,o,H,x);r['corners']=c['corners'];r['min_slack']=c['slack'];assert res['scip']['lower']<=r['cost']<=res['scip']['cost'],(meta,res)
                r['check_seconds']=time.perf_counter()-ts
            meta.update({f'{k}_{key}':v for key,v in r.items()})
        assert digest(g,u,o,H)==meta['input_hash'];np.savez_compressed(path,**outputs['box'],scip=outputs['scip']['mask']);rows.append(meta);save(label,rows)
        print(h+1,job,'scip',res['scip']['lower'],res['scip']['cost'],round(res['scip']['seconds'],3),'box',res['box']['cost'],res['box']['closed'],round(res['box']['seconds'],3))
    validate(kind)

def validate(kind):
    recorded=read('clock_'+kind);by={row['job']:row for row in recorded};assert len(by)==len(recorded)
    if kind=='riga':old={(int(r['case']),r['tier'],r['target']):int(r['upper']) for r in read('box_full')if r['closed']=='1'}
    else:old={(int(r['case']),r['tier'],r['screen']):int(r['upper']) for r in read(f'sparse4_{kind}_all')if r['verified']=='1' and r['flip']=='0'}
    summary=[];count=0;corners=0;both=0;closed=0
    for m,g,u,o,H,_ in tasks(kind):
        key=(m['case'],m['tier'],m['screen']);job=kind+'_'+'_'.join(map(str,key));row=by.pop(job);count+=1;assert digest(g,u,o,H)==row['input_hash'];out=dict(np.load(D/(job+'.npz')))
        for tag,mask in [('box',out['mask']),('scip',out['scip'])]:
            assert int(row[tag+'_cost'])==mask.sum();slack=direct_check(g,u,o,H,mask);assert abs(slack-float(row[tag+'_margin']))<1e-7
        if row['box_closed']=='1':
            fee=int(row['box_cost']);z=check(dict(**row,upper=fee),g,u,o,H,out);corners+=z['corners'];closed+=1
            if key in old:assert fee==old[key]
            assert int(row['scip_lower'])<=fee<=int(row['scip_cost']);both+=int(row['scip_closed'])
        if key in old:assert int(row['scip_lower'])<=old[key]<=min(int(row['box_cost']),int(row['scip_cost']))
    assert not by
    for rg in ['all',*sorted({x['tier']for x in recorded})]:
        rr=[x for x in recorded if rg=='all' or x['tier']==rg]
        for method in ('box','box+replay','scip'):
            k=method.split('+')[0];t=np.array([float(x[k+'_seconds'])+(float(x['box_check_seconds']) if '+' in method else 0)for x in rr]);exact=np.array([int(x[k+'_closed'])for x in rr],bool)
            row=dict(family=kind,subset=rg,method=method,n=len(rr),closed=int(exact.sum()),median_return=np.median(t),q90_return=np.quantile(t,.9),max_return=max(t))
            for sec in BUDGET:row[f'within_{int(1000*sec)}ms']=int((exact&(t<=sec)).sum())
            summary.append(row)
            if rg=='all':print(row)
    save('clock_summary_'+kind,summary);dump(f'results/tables/clock_verified_{kind}.json',dict(status='PASS',instances=count,primal_rechecks=2*count,box_exact=closed,both_exact=both,integer_corners=corners))
if __name__=='__main__':
    if sys.argv[1]=='warm':warm()
    else:
        for name in sys.argv[2:] or FAMILIES:{'run':run,'check':validate}[sys.argv[1]](name)

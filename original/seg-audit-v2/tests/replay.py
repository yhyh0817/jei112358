"""Check saved output against newly reconstructed inputs and V1 integer proof code."""
from analysis import *
from scipy.optimize import linear_sum_assignment
from ima_eval import SCORE,panel

def review_design():
    # Independent row/reader indexing, separate Hungarian assignment, no -8 padding.
    z=dict(np.load(SCORE));rows,ix=panel(z,'primary');js=[0,3,4,6];ix=ix[:,js];keep=(ix>=0).sum(1)>=2;ix=ix[keep];rows=rows[keep];n=len(rows);w=z['values'][0,ix];w[ix<0]=np.nan
    with (OUT/'new_design.csv').open(encoding='utf-8-sig') as stream:design=list(csv.DictReader(stream))
    info=[];payload={'rows':rows,'ix':ix};ii=np.arange(n);assert len(design)==72 and n==669
    for r in design:
        rng=np.random.default_rng(int(r['seed']));o=np.array([rng.choice(np.flatnonzero(row>=0)) for row in ix]);a,b=[list(z['models']).index(r[s]) for s in ('a','b')]
        d=(w[:,:,a]-w[:,:,b])*int(r['sign']);initial=d[ii,o].sum();assert initial>0
        col=np.sort(o)[::-1];x,y=linear_sum_assignment(np.where(np.isnan(d[:,col]),np.inf,d[:,col]));chosen=col[y];assert np.array_equal(np.sort(chosen),np.sort(o)) and np.all(ix[ii,chosen]>=0)
        value=d[ii,chosen].sum();gap=-value/n;cut={'sign':0.,'lead001':.001,'lead020':.02}[r['screen']];assert abs(initial-value-float(r['fully_known']))<1e-8
        assert (gap>cut)==bool(int(r['possible'])) and abs(initial+n*cut-float(r['threshold']))<1.e-8
        # Compute the true gain again directly from intersections and mask areas.
        ref=ix[ii,chosen];scores=[]
        for model in (a,b):
            den=z['ref'][ref]+z['area'][rows,model];scores.append(np.divide(2*z['ref_pred'][ref,model],den,out=np.ones(n),where=den>0))
        assert abs((scores[0]-scores[1]).mean()*int(r['sign'])+gap)<1e-11
        info.append(dict(job=r['job'],seed=r['seed'],a=r['a'],b=r['b'],initial=initial/n,opposite=gap,cut=cut,possible=int(gap>cut),n_changes=int((chosen!=o).sum()),quota_preserved=1))
        payload[r['job']]=np.stack([o,chosen]).astype(np.int8)
    assert sum(x['possible'] for x in info)==54;table(OUT/'assignment_review.csv',info);np.savez_compressed(OUT/'assignments.npz',**payload)
    return dict(total=72,possible=54,distinct_with_tiers_merged=len({(x['seed'],x['a'],x['b'],x['cut']) for x in info if x['possible']}),excluded=18)

def review():
    ts=NOW();validate_protocol();sign=json.loads((V/'protocol/trial_start.json').read_text())['sha256'];assert all(hashfile(V/f)==h for f,h in sign.items());data=load_rows();design=review_design();items={name(x[0]):x for x in all_items()}
    assert len(items)==232;costs={};stats=collections.Counter();other={};same=0;prev={};mins=[float('inf')]*3;proofs=collections.defaultdict(list)
    for j,r in enumerate(data):
        deadline();job=r['job'];method=r['method'];m,g,u,o,H,lim=items[job];assert r['hash']==digest(g,u,o,H);path=PACK/(r['packet']+'.npz');assert hashfile(path)==r['sha256']
        with np.load(path,allow_pickle=False) as f:w=dict(f)
        assert w['mask'].sum()==r['cost']
        if method=='SCIP':
            other[job]=(r['lower'],r['cost']);res=direct_check(g,u,o,H,w['mask']);assert abs(res-r['margin'])<1e-9;stats['scip_masks']+=1;continue
        assert r['closed'] and len(w['tree'])==r['tree_nodes'];z=verify(g,u,o,H,r,w)
        assert z['corners']==r['corners'] and z['slack']==r['slack'] and abs(z['margin']-r['margin'])<1e-9
        assert costs.setdefault(job,r['cost'])==r['cost'];stats['checked']+=1;stats['corners']+=z['corners'];stats['full_dp']+=z['full_dp']
        for k,key in enumerate(('margin','feasible_slack','slack')):
            if key!='slack' or r['cost']>0:mins[k]=min(mins[k],float(z[key]))
        proofs[(job,r['rep'])].append((method,r['sha256']))
        if j%300==0:print(j+1,len(data),round(NOW()-ts,1))
    assert len(costs)==232 and len(other)==18 and stats['checked']==3480
    for j,(a,b) in other.items():assert a<=costs[j]<=b
    for f in ('ima','riga','bsds'):
        for x in read('clock_'+f):assert int(x['box_cost'])==costs[x['job']]
    for pair in proofs.values():
        h=dict(pair);assert len(h)==5;same+=int(h['E']==h['C'])
    assert min(mins)>0;stats.update(dict(input_tasks=len(items),same_E_C_files=same));result=dict(at=stamp(),passed=True,counts=dict(stats),min_margin=mins[0],min_upper_slack=mins[1],min_lower_slack=mins[2],new_design=design,seconds=NOW()-ts);pj(OUT/'independent.json',result);print(result)
if __name__=='__main__':
    with stayawake():review()

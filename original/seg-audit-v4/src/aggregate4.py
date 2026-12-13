"""Deterministic aggregation of raw rows. Timing resamples use entire process rounds, never candidate triples."""
from common4 import *
import math
from functools import lru_cache
@lru_cache(None)
def samples(n):
    x=np.array(list(itertools.combinations_with_replacement(range(n),n)),int);w=[]
    for z in x:w.append(math.factorial(n)//math.prod(math.factorial(j) for j in Counter(z).values()))
    assert sum(w)==n**n
    return x,np.array(w)
def interval(a,c):
    # Six round IDs with replacement, keeping order dependence across all tasks within a process.
    x,w=samples(a.shape[1]);rat=np.median(np.median(a[:,x],axis=2)/np.median(c[:,x],axis=2),axis=0)
    ix=rat.argsort();q=np.cumsum(w[ix])/w.sum();return rat[ix[np.searchsorted(q,[.025,.975])]]

def groups(data):
    yield 'main', [v for v in data if not v['old8']]
    for label in ['original','transfer','confirm']:
        yield label, [v for v in data if not v['old8'] and v['group']==label]
    yield 'all',data
    yield 'old8',[v for v in data if v['old8']]
    yield 'original_all',[v for v in data if v['group']=='original']
    yield 'historic203',[v for v in data if v['group']!='confirm']
    for key,low,high in [('small',0,100000),('medium',100000,1000000),('large',1000000,10**12)]:
        yield key,[v for v in data if not v['old8'] and low<=v['total']<high]

def ablation():
    data=load(O/'full_inventory.json');raw=lines(O/'full_ablation.jsonl');ab={x['name']:x for x in raw};assert len(data)==len(raw)==len(ab)==253
    sheet=[];agg=[];checks=[];notes=[]
    for row in data:
        z=ab[row['name']];assert z['strict']['same']==row['strict'] and z['outer']['same']==row['outer']
        for r in z['spots']:checks.append(dict(name=z['name'],remove_a=r[0],remove_b=r[1],insert=r[2],L=r[3],U=r[4]))
        for tag in ['strict','outer']:
            b=z[tag];assert b['total']==row['total'] and 0<=b['fixed']<=b['ends']<=b['same']<=b['separate']<=min(b['lower'],b['upper'])<=max(b['lower'],b['upper'])<=b['total']
            assert b['ends']+b['inside_only']==b['same'] and b['lower']+b['upper']-b['separate']<=b['total']
            x=dict(group=row['group'],name=z['name'],old8=row['old8'],mode=tag,**b)
            x.update(extra_without_lower=b['upper']-b['same'],extra_without_upper=b['lower']-b['same'],different_value_only=b['separate']-b['same'],neither=b['total']-b['lower']-b['upper']+b['separate'])
            sheet.append(x)
    for tag in ['strict','outer']:
        for label,rows in groups(data):
            names={r['name'] for r in rows};z=[r for r in sheet if r['name'] in names and r['mode']==tag];assert len(z)==len(rows)
            w=dict(group=label,mode=tag,tasks=len(rows),active=sum(x['total']>0 for x in z))
            for key in list(z[0])[4:]:
                v=np.array([r[key] for r in z]);w[key]=int(v.sum());w[key+'_tasks']=int((v>0).sum());w[key+'_median']=float(np.median(v))
            for key in ['lower','upper','separate']:
                w[key+'_only_positive']=sum(x[key]>0 and x['same']==0 for x in z)
                w[key+'_when_same_empty']=sum(x[key] for x in z if x['same']==0)
            w['interior_tasks_no_end']=sum(x['same']>0 and x['ends']==0 for x in z)
            w['strict_nonempty_outer_no_end']=sum(ab[k]['strict']['same']>0 and ab[k]['outer']['ends']==0 for k in names)
            w['pass_both']=int(min(w['extra_without_lower_tasks'],w['extra_without_upper_tasks'])>=5);agg.append(w)
    for r in data:
        s=ab[r['name']]['strict'];z=ab[r['name']]['outer']
        if any(s[k]!=z[k] for k in s): notes.append(dict(name=r['name'],**{k:z[k]-s[k] for k in s}))
    writecsv(O/'ablation_cases.csv',sheet);writecsv(O/'ablation_summary.csv',agg);writecsv(O/'direct_spots.csv',checks)
    if notes:writecsv(O/'rounding_changes.csv',notes)
    save(O/'ablation_check.json',dict(at=now(),raw=sha(O/'full_ablation.jsonl'),n=len(raw),total=sum(t['total'] for t in data),spots=len(checks),differences_any=len(notes),differences_same=sum(q['same']!=0 for q in notes),differences_ends=sum(q['ends']!=0 for q in notes),positive_spots=sum(q['L']<=q['U'] for q in checks),gate=all(x['pass_both'] for x in agg if x['group'] in ['original','transfer','confirm'] and x['mode']=='strict')))
    for r in agg:
        if r['group'] in ['all','original','transfer','confirm','main']:print({k:r[k] for k in ('mode','group','tasks','active','total','lower','upper','separate','same','ends','extra_without_lower_tasks','extra_without_upper_tasks','different_value_only_tasks','separate_only_positive','interior_tasks_no_end')})

def verify_timing():
    data=load(O/'full_inventory.json');obs=defaultdict(list);run_info=[];cpus=set();pids=[]
    for rnd in range(6):
        f=O/f'full_timing_{rnd}.jsonl';completion=load(f.with_suffix('.json'));a=lines(f);assert sha(f)==completion['sha256'] and len(a)==completion['n']==len(data)==253
        run_info.append(completion);env=load(O/f'full_env_{rnd}.json');cpus.add(env['used']);pids.append(env['pid']);assert set(env['threads'].values())=={'1'}
        assert len({r['name'] for r in a})==len(a)
        for idx,x in enumerate(a):
            assert x['slot']==idx and x['round']==rnd;obs[x['name']].append(x)
    assert len(cpus)==1 and len(obs)==253
    paired=[];times={};detailed=[]
    for r in data:
        name=r['name'];a=obs[name];assert len(a)==6
        if not r['total']:
            assert all(z['skip']=='no insertion' for z in a);continue
        assert len({z['sample_id'] for z in a})==1
        assert {z['sample']['order'] for z in a}=={''.join(k) for k in itertools.permutations('ABC')}
        assert Counter(z['full']['order'] for z in a)=={'BC':3,'CB':3}
        row={k:r[k] for k in ['name','group','family','task','n','m','b','old8','total','strict']};row.update(hidden=r['n']-r['m'],pairs=r['pairs'],sampled=a[0]['sample']['num'],parse_ms=1000*np.median([z['parse_seconds'] for z in a]))
        assert row['sampled']==min(128,row['pairs'])*row['hidden']
        x={}
        for test,methods in [('sample','ABC'),('full','BC')]:
            n=row['total' if test=='full' else 'sampled'];assert len({z[test]['hash'] for z in a})==1 and all(z[test]['num']==n for z in a)
            if test=='full':assert all(z[test]['kept']==r['strict'] for z in a)
            for m in methods:
                key=test+'_'+m;v=[z[test]['times'][m] for z in a];assert all(r0['output_bytes']==16*n and r0['total']>r0['kernel']>0 for r0 in v)
                assert len({tuple(r0['prices']) for r0 in v})==1
                for metric in ['build','layout','kernel','total','lo','hi']:
                    field=key+'_'+metric;x[field]=np.array([1000*t[metric] for t in v]);row[field+'_ms']=float(np.median(x[field]))
                for metric in ['arrays_bytes','query_bytes','output_bytes']:row[key+'_'+metric]=v[0][metric]
                for i,t in enumerate(v):detailed.append(dict(name=name,group=r['group'],round=i,test=test,method=m,first=int(a[i][test]['order'][0]==m),**{k:v for k,v in t.items() if k!='prices'},prices_lo=t['prices'][0],prices_hi=t['prices'][1]))
            for m in methods[:-1]:
                for metric in ['kernel','total','lo','hi']:
                    row[f'{test}_{m}_over_C_{metric}']=np.median(x[f'{test}_{m}_{metric}'])/np.median(x[f'{test}_C_{metric}'])
        times[name]=x;paired.append(row)
    assert len(paired)==251 and all(x['old8'] in [0,1] for x in paired);writecsv(O/'timing_paired.csv',paired);writecsv(O/'timing_long.csv',detailed)
    summary=[];byround=[]
    for label,rows in groups(paired):
        for test,m in [('sample','A'),('sample','B'),('full','B')]:
            for metric in ['kernel','total','lo','hi']:
                mats=[np.array([times[r['name']][f'{test}_{method}_{metric}'] for r in rows]) for method in [m,'C']];a,c=mats
                vals,base=np.median(a,axis=1),np.median(c,axis=1);rat=vals/base;med=np.median(rat);win=int((rat>1).sum());p10,p90=np.quantile(rat,[.1,.9]);rounds=np.median(a/c,axis=0)
                v=dict(group=label,test=test,comparison=m+'/C',measure=metric,tasks=len(rows),evaluations=sum(r['sampled' if test=='sample' else 'total'] for r in rows),median=med,p10=p10,p90=p90,win=win,slower=int((rat<1).sum()),tie=int((rat==1).sum()),win_fraction=win/len(rows),gate=int(win*4>=len(rows)*3 and med>=2),ref_ms=np.median(vals),batch_ms=np.median(base),ref_sum_s=vals.sum()/1000,batch_sum_s=base.sum()/1000,total_ratio=vals.sum()/base.sum(),round_min=rounds.min(),round_max=rounds.max())
                if metric in ['kernel','total'] and label in ['main','old8','original','transfer','confirm','all']:
                    v['round_boot_lo'],v['round_boot_hi']=interval(a,c)
                summary.append(v)
                if metric in ['kernel','total']:
                    for j in range(6):
                        first=np.array([obs[r['name']][j][test]['order'].index(m)<obs[r['name']][j][test]['order'].index('C') for r in rows]);ratios=a[:,j]/c[:,j]
                        for kind,mask in [('all',np.ones(len(first),bool)),('ref_first',first),('batch_first',~first)]:
                            if mask.any():byround.append(dict(group=label,test=test,comparison=m+'/C',measure=metric,round=j,order=kind,n=mask.sum(),median=np.median(ratios[mask]),win_fraction=np.mean(ratios[mask]>1)))
                if label in ['main','old8'] and metric in ['kernel','total']:print(v)
    writecsv(O/'timing_summary.csv',summary);writecsv(O/'timing_rounds.csv',byround)
    old={(x['family'],int(x['task'])):x for x in readcsv(S/'results/speed_check.csv')};dups=[]
    for r in paired:
        if r['old8']:
            q=old[r['family'],r['task']];assert r['sampled']==int(q['triples']);dups.append(dict(name=r['name'],triples=r['sampled'],old_ratio=float(q['ratio']),retest_ratio=r['sample_A_over_C_kernel'],retest_total=r['sample_A_over_C_total'],shared_total=r['full_B_over_C_total']))
    assert len(dups)==len(old)==8;writecsv(O/'old8_retest.csv',dups)
    save(O/'timing_check.json',dict(at=now(),jobs=len(data),active=len(paired),main=sum(1-x['old8'] for x in paired),pids=pids,logical_cpu=next(iter(cpus)),rounds=run_info,old8_previously=np.median([q['old_ratio'] for q in dups]),all_hashes_stable=True,balanced=True,full_evaluations_per_round=sum(r['total'] for r in paired),sample_evaluations_per_round=sum(r['sampled'] for r in paired),primary=next(r for r in summary if r['group']=='main' and r['test']=='full' and r['measure']=='total')))
if __name__=='__main__':
    check(180)
    if sys.argv[1]=='ablation':ablation()
    elif sys.argv[1]=='timing':verify_timing()
    else:raise ValueError(sys.argv)

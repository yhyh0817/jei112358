"""Paired pre-registered summaries. Ratios are calculated within each input first."""
from benchmark import *
from statistics import median

def load_rows():
    raw=OUT/'trial.jsonl';summary=json.loads((OUT/'trial_end.json').read_text());assert summary['sha256']==hashfile(raw)
    rows=[json.loads(x) for x in raw.read_text(encoding='utf8').splitlines()];schedule=json.loads((OUT/'schedule.json').read_text());assert len(rows)==sum(len(x['order']) for x in schedule)
    assert len({r['packet'] for r in rows})==len(rows)
    for r in rows:
        x=schedule[r['idx']];assert r['job']==x['job'] and r['rep']==x['rep'] and x['order'][r['pos']]==r['method']
    return rows

def analysis():
    rows=load_rows();table(OUT/'timings.csv',rows);parts=collections.defaultdict(list);sci={}
    for r in rows:
        if r['method']=='SCIP':sci[r['job']]=r
        else:parts[r['job'],r['method']].append(r)
    data={}
    for (job,method),rr in parts.items():
        assert len(rr)==3 and {r['rep'] for r in rr}=={0,1,2};x=rr[0];assert len({r['cost'] for r in rr})==1
        if job not in data:data[job]={k:x[k] for k in ['job','case','family','tier','screen','pilot','cost','hash']}
        d=data[job];assert d['cost']==x['cost'] and d['hash']==x['hash']
        for k in ('total','seconds','replay','tree_nodes','nodes','corners','initial','precut','prechecks','stable','touched','projects','full_dp','closed'):
            if k in x:d[method+'_'+k]=median([r[k] for r in rr]) if k!='closed' else min(r[k] for r in rr)
    D=list(data.values());old=[x for x in D if x['family']!='new'];new=[x for x in D if x['family']=='new'];assert len(old)==214 and len(new)==len(sci)
    for f in ('ima','bsds','riga'):
        for x in read('clock_'+f):
            m=data[x['job']];assert x['input_hash']==m['hash'] and int(x['box_cost'])==m['cost'];m.update(scip_source='V1',scip_seconds=float(x['scip_seconds']),scip_lower=int(x['scip_lower']),scip_cost=int(x['scip_cost']),scip_closed=int(x['scip_closed']))
    for x in new:
        q=sci[x['job']];x.update(scip_source='new',**{'scip_'+k:q[k] for k in ['seconds','lower','cost','closed']})
    for x in D:assert x['scip_lower']<=x['cost']<=x['scip_cost']
    table(OUT/'per_case.csv',sorted(D,key=lambda d:(d['family'],d['case'],d['screen'])))
    groups={'old':old,'old_nonpilot':[x for x in old if not x['pilot']],'new':new,**{f:[x for x in D if x['family']==f] for f in ('ima','bsds','riga')}}
    groups.update({s+'_'+t:[r for r in groups[s] if r['tier']==t] for s in ('ima','new','riga') for t in ('none','area_overlap')})
    def vector(g,m,k='total'):return np.array([float(x[m+'_'+k]) for x in g])
    times=[];pair=[];lookup={}
    for label,g in groups.items():
        if not g:continue
        for m in (*METHODS,'scip'):
            tim=vector(g,m,'seconds' if m=='scip' else 'total');closed=vector(g,m,'closed').astype(bool)
            z=dict(group=label,method=m,n=len(g),closed=int(closed.sum()),generate_ms=1000*np.median(vector(g,m,'seconds')),replay_ms=1000*np.median(vector(g,m,'replay')) if m!='scip' else '',median_ms=1000*np.median(tim),p90_ms=1000*np.quantile(tim,.9),max_ms=1000*tim.max(),sum_seconds=tim.sum())
            for t in (100,1000,5000):z['closed_'+str(t)+'ms']=int((closed&(1000*tim<=t)).sum())
            if m!='scip':z.update(nodes=np.median(vector(g,m,'nodes')),tree_nodes=np.median(vector(g,m,'tree_nodes')),total_corners=int(vector(g,m,'corners').sum()))
            times.append(z)
        for m,base in [('R','V1'),('E','R'),('C','R'),('C','E'),('A','R'),('A','C'),('A','E'),('C','V1'),('E','V1')]:
            a=vector(g,m);b=vector(g,base);v=a/b;reps=[]
            for trial in range(3):
                rep=lambda x,k:next(t['total'] for t in parts[x['job'],k] if t['rep']==trial)
                reps.append(np.median([rep(x,m)/rep(x,base) for x in g]))
            row=dict(group=label,method=m,base=base,n=len(g),ratio=np.median(v),wins=int((a<b).sum()),win_rate=(a<b).mean(),reduction=1-np.median(v),p10=np.quantile(v,.1),p90=np.quantile(v,.9),delta_ms=np.median(b-a)*1000,delta_all_s=(b-a).sum(),generation_ratio=np.median(vector(g,m,'seconds')/vector(g,base,'seconds')),**{f'rep{j}':vv for j,vv in enumerate(reps)})
            pair.append(row);lookup[label,m,base]=row
        if label in ('ima','riga','bsds','new','old','old_nonpilot'):print(label,'n',len(g),'ms',*[f"{x['method']}={x['median_ms']:.3f}" for x in times[-6:]],'ratios',*[f"{x['method']}/{x['base']}={x['ratio']:.3f}" for x in pair[-9:-2]])
    table(OUT/'times.csv',times);table(OUT/'ratios.csv',pair)
    def gate(m,base,cut,win):
        take=lambda label:lookup[label,m,base];checks=dict(old=take('old')['ratio']<=cut,new=take('new')['ratio']<=cut,**{f:take(f)['ratio']<=1.05 for f in ('ima','bsds','riga')},new_wins=take('new')['win_rate']>=win)
        return dict(checks=checks,pass_time=all(checks.values()))
    tests={m+'_vs_R':gate(m,'R',.85,.7) for m in ('E','C','A')};tests.update(C_vs_E=gate('C','E',.95,0),A_vs_E=gate('A','E',.95,0),A_vs_C=gate('A','C',.95,0))
    precut=[]
    for k,g in groups.items():
        tot=lambda a:vector(g,'A',a).sum();precut.append(dict(group=k,stable=tot('stable'),touched=tot('touched'),precut=tot('precut'),prechecks=tot('prechecks'),stable_rate=tot('stable')/max(tot('touched'),1),early_rate=tot('precut')/max(tot('prechecks'),1)))
    table(OUT/'stability.csv',precut);pj(OUT/'verdict_timing.json',dict(checks=tests,all_closed=all(r['closed'] for r in rows if r['method']!='SCIP'),number=len(rows),same_masks_E_C=sum(all(x['sha256']==y['sha256'] for x,y in zip(parts[d['job'],'E'],parts[d['job'],'C'])) for d in D)))
    print('timing gates', {k:bool(v['pass_time']) for k,v in tests.items()})
if __name__=='__main__':analysis()

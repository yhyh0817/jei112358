"""Rerun public-only tests and economic lower-bound checks on the additional models."""
from pathlib import Path
import sys,importlib.util,collections,json,csv,hashlib,time,os
import numpy as np
file=Path(__file__).resolve().parent/'review_all.py';spec=importlib.util.spec_from_file_location('rall',file);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
OUT=mod.OUT;V=mod.V;R=mod.R

def load(key):
    p=OUT/(key+'.jsonl');summary=json.loads((OUT/(key+'_done.json')).read_text());assert summary['sha256']==mod.hashfile(p);rows=[json.loads(q) for q in p.read_text().splitlines()];assert len(rows)==138;return {x['task']:x for x in rows}
def execute(label,source):
    start=time.perf_counter();jobs=load(source);checks=load(source+'_review');outside=load(label);assert set(outside)==set(jobs)==set(checks)
    base=load('transfer');meta={int(r['task']):r for r in csv.DictReader((R/'results/tables/review_two_cases.csv').open(encoding='utf-8-sig')) if r['family']=='transfer'};assert set(base)==set(jobs)==set(meta)
    ctrl=0;count=0;rec=[];results=[];cached={}
    if source!='organizer':cached={r['j']:r for r in json.loads((OUT/'joint_public_second.json').read_text())}
    for j,row in outside.items():
        report=checks[j];claim=jobs[j];assert report['checked']==claim['lb'] and report['upper']==claim['ub']==row['m'] and report['pass_lower'];assert row['filehash']==claim['sha256'];assert claim['closed']==row['closed']==int(claim['lb']==claim['ub']);assert base[j]['b']==row['b'] and base[j]['m']==claim['initial'] and row['b']<=claim['lb']<=claim['ub']<=claim['initial']
        assert Path(row['original']).resolve()==(V/claim['packet']).resolve();h,verified=mod.check(row,label);count+=verified
        if row['b']==row['m']:state='simple'
        elif row['lower']==row['m']:state='proved'
        elif 'endpoints' in row['witnesses']:state='endpoint'
        elif 'interior' in row['witnesses'] and not row['outer_ends']:state='interior'
        else:state='open'
        if state=='interior' or (state=='endpoint' and ctrl<2):
            if state=='endpoint':ctrl+=1
            if j in cached and cached[j]['hash']==row['filehash']:record=cached[j]
            else:
                r=mod.z.endpoints(Path(row['original']));assert r['full']==row['total'];found=r['left']['successful']+r['right']['successful'];assert row['outer_ends']<=found<=2*row['outer_ends'];record=dict(j=j,hash=row['filehash'],**r)
            rec.append(record);print('second',j,record['left']['successful'],record['right']['successful'],round(time.perf_counter()-start,1))
        results.append(dict(j=j,dataset=meta[j]['dataset'],model_a=meta[j]['a'],model_b=meta[j]['b'],group=meta[j]['group'],level=meta[j]['tier'],margin=meta[j]['margin'],initial=claim['initial'],b=row['b'],lower=claim['lb'],upper=claim['ub'],closed=claim['closed'],min_saved=claim['initial']-claim['ub'],max_saved=claim['initial']-claim['lb'],state=state,primary_lower=row['lower'],checked=verified,rule=report['rule'],seconds=claim['seconds'],pilot=row['pilot']))
    (OUT/(label+'_second.json')).write_text(json.dumps(rec,indent=2))
    with (OUT/(label+'_organizer.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    summary={}
    for tag,rs in [('all',results),('closed',[x for x in results if x['closed']]),('nonpilot',[x for x in results if x['closed'] and not x['pilot']]),('pap',[x for x in results if x['closed'] and x['dataset']=='pap']),('ima',[x for x in results if x['closed'] and x['dataset']=='ima'])]:
        states=collections.Counter(x['state']for x in rs);summary[tag]=dict(cases=len(rs),states=states,nontrivial=len(rs)-states['simple'],improved=sum(x['min_saved']>0 for x in rs),sum_fixed=sum(x['initial'] for x in rs),sum_primary=sum(x['b'] for x in rs),min_saved=sum(x['min_saved'] for x in rs),max_saved=sum(x['max_saved'] for x in rs))
    summary.update(passed=True,seconds=time.perf_counter()-start,certificates=count,endpoints=len(rec),lower_methods=collections.Counter(x['rule'] for x in results));(OUT/(label+'_checks.json')).write_text(json.dumps(summary,indent=2));print(label,summary)
if __name__=='__main__':execute(*sys.argv[1:])

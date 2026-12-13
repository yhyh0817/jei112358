from core3 import *
from collections import Counter

def shape():
 assert load(O/'shape_full_review.json')['passed'];rows=lines(O/'shape_full.jsonl');out=[]
 for q in rows:
  z={k:q[k]for k in ('scan','task','target','model_a','model_b','tier','margin','pilot','before','n','slots','tried','endpoints','seconds','original')}
  z['group']='original' if q['scan']=='sweep_all' else 'transfer';z['old_hit']=int(q['before'] in ['interior','endpoint']);z['old_interior']=int(q['before']=='interior');z['old_no_endpoints']=int(q['endpoints']==0)
  for lab in ['main','strict']:
   a=q['cert'].get(lab);z[lab]=int(a is not None);z[lab+'_interior']=int(a is not None and not q['endpoints']);z[lab+'_slot']=a['added'] if a else None;z[lab+'_packet']=a['path'] if a else '';z[lab+'_copy_both']=int(a is not None and all(a['same']));z[lab+'_distinct_both']=int(a is not None and not any(a['same']))
   if a:
    for j,m in enumerate(a['geometry']):
     for k,val in zip(('dice','relative_hd95','area_ratio','compactness','source_compactness'),m):z[f'{lab}_{j}_{k}']=val
  for k in ['templates','unique','connected','accepted','strict']:z['tested_'+k]=sum(v[k] for v in q['counts'])
  out.append(z)
 writecsv(O/'shape_cases.csv',out);report=[]
 for group in ('original','transfer','all'):
  for label in ('all','without_pilot','disc','cup','none','area','area_overlap','interior','endpoint'):
   rr=[r for r in out if (group=='all' or r['group']==group) and (label=='all' or label in (r['target'],r['tier'],r['before']) or (label=='without_pilot' and not r['pilot']))]
   if not rr:continue
   d=dict(group=group,subset=label,n=len(rr));d.update({k:sum(r[k] for r in rr) for k in ['old_hit','old_interior','main','main_interior','strict','strict_interior','main_copy_both','main_distinct_both','tested_templates','tested_accepted']})
   for lab in ('main','strict'):
    slots={r[lab+'_slot'] for r in rr if r[lab+'_interior']};d[lab+'_unique_interior_slot']=len(slots);d[lab+'_changed_both_interior']=sum(r[lab+'_distinct_both'] for r in rr if r[lab+'_interior'])
   report.append(d)
   if label=='all':print(d)
 writecsv(O/'shape_summary.csv',report)

def ext(group):
 assert load(O/f'{group}_pass.json')['passed'];jobs=lines(O/f'{group}_organizer.jsonl');rd={z['task']:z for z in lines(O/f'{group}_read.jsonl')};models=readcsv(O/f'{group}_models.csv');warnings={(z['target'],z['model'])for z in models if z['warn']=='1'};cases=[]
 for r in sorted(jobs,key=lambda z:z['task']):
  z={k:v for k,v in r.items() if k not in ['fixed','joint']};z['weak']=int(any((z['target'],z[x]) in warnings for x in ['model_a','model_b']));z['classification']=r['status'];z['main']=0;z['both']=0
  if r['status']=='stable':
   q=rd[r['task']];assert q['m']==r['joint']['ub'];z.update(classification=q['classification'],lower=q['lower'],packet=q['source'],main=int(q['closed'] and q['m']>q['b']),both=int(r['fixed']['closed'] and q['closed']))
   for name in ('fixed','joint'):
    for k in ['lb','ub','closed','seconds','stop']:z[name+'_'+k]=r[name][k]
   z['min_saving']=max(0,z['fixed_lb']-z['joint_ub']);z['max_saving']=z['fixed_ub']-z['joint_lb'];assert 0<=z['min_saving']<=z['max_saving']
   if q['study']:
    for k in ['outer','outer_ends','strict','strict_ends','total','lift_fail']:z[k]=q['study'][k]
    for k in ['attempts','eligible','candidates','distinct','hits']:z['expert_'+k]=q['direct'].get(k,0)
    w=q['direct']['found'];z['actual']=int(bool(w));z['actual_slot']=w['added'] if w else None;z['actual_expert']=w['expert'] if w else None;z['actual_packet']=w['path'] if w else '';z['actual_equal']=int(bool(w and w['same_initial']));z['actual_interior']=int(w is not None and not q['study']['outer_ends']);z['actual_new']=int(bool(w and not q['study']['witnesses']))
  cases.append(z)
 writecsv(O/f'{group}_cases.csv',cases);report=[]
 for lab in ['all','no_warning','disc','cup','tier0','tier1','tier2','margin0','margin1','margin20']:
  v=[r for r in cases if lab=='all' or (lab=='no_warning' and not r['weak']) or lab in [r['target'],'tier'+str(r['tier']),'margin'+str(r['margin'])]]
  base=[z for z in v if z['status']=='stable'];matched=[z for z in base if z['both']];main=[z for z in base if z['main']];extra=[z for z in base if not z['joint_closed']];res=dict(group=group,subset=lab,all=len(v),flip=sum(z['status']=='flip' for z in v),tie=sum(z['status']=='tie' for z in v),rounding=sum(z['status']=='rounding' for z in v),stable=len(base),nontrivial=len(main),simple=sum(z['classification']=='simple' for z in base),joint_unresolved=len(extra),matched=len(matched),improved=sum(z['min_saving']>0 for z in matched),fixed=sum(z['fixed_ub']for z in matched),joint=sum(z['joint_ub']for z in matched),primary=sum(z['b']for z in matched),all_lb_saving=sum(z['min_saving']for z in base),all_ub_saving=sum(z['max_saving']for z in base))
  for k in ['proved','endpoint','interior','other','open']:res[k]=sum(r['classification']==k for r in main);res[k+'_unclosed']=sum(r['classification']==k for r in extra)
  for k in ['expert_attempts','expert_eligible','expert_candidates','expert_distinct','expert_hits','actual','actual_interior','actual_equal','actual_new','total']:res[k]=sum(z.get(k,0) for z in main)
  res.update(actual_unique_images=len({r['actual_slot'] for r in main if r['actual']}),actual_unclosed=sum(r.get('actual',0) for r in extra),pairs_interior=len({(r['model_a'],r['model_b']) for r in main if r['classification']=='interior'}));report.append(res)
  if lab in ('all','no_warning'):print(res)
 writecsv(O/f'{group}_summary.csv',report)
if __name__=='__main__':
 if sys.argv[1]=='shape':shape()
 else:ext(sys.argv[1])

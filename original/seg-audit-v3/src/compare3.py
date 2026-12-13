"""Supplementary descriptive comparisons, does not change the experiment gates."""
from core3 import *
from collections import Counter

def cameras():
 rows=[]
 for group in ('forus','confirm'):
  info=readcsv(O/f'{group}_inventory.csv');pred=np.load(D/f'{group}_pred.npy',mmap_mode='r');m=np.load(D/f'{group}_y.npy',mmap_mode='r');levels=sorted({r['camera'] for r in info});names=['unet','resunet','fpn','atrous']
  for r in readcsv(O/f'{group}_models.csv'):
   t=int(r['target']=='cup');a=names.index(r['model']);x=np.unpackbits(pred[:,a,t],axis=-1);y=np.unpackbits(m[:,:2,t],axis=-1);xa=x.sum((1,2));ya=y.sum((2,3));ds=2*(x[:,None]&y).sum((2,3))/(xa[:,None]+ya);assert abs(ds.mean()-float(r['avg']))<1e-12 and int((xa==0).sum())==int(r['empty'])
   for cam in levels:
    sel=np.array([v['camera']==cam for v in info]);avg=ds[sel];empty=(xa[sel]==0);rows.append(dict(group=group,camera=cam,target=r['target'],model=r['model'],entries=int(sel.sum()),mean=avg.mean(),expert1=avg[:,0].mean(),expert2=avg[:,1].mean(),median= np.median(avg.mean(1)),p10=np.quantile(avg.mean(1),.1),empty=int(empty.sum()),empty_fraction=empty.mean(),low=int(avg.mean()<.5 or empty.mean()>.1)))
 writecsv(O/'camera_models.csv',rows)
 for cam in ['Forus','Bosch','Remidio']:
  for t in ['disc','cup']:
   part=[z for z in rows if z['camera']==cam and z['target']==t];v=[z['mean']for z in part];print(cam,t,min(v),max(v),max(z['empty_fraction']for z in part),[z['model']for z in part if z['low']])

def compare():
 groups=['confirm','dedup','matched','screened'];tab={};direct={};summ=[];hits=[];paired=[];point=[];cases=[]
 for g in groups:
  rows=readcsv(O/f'{g}_cases.csv');tab[g]={int(q['task']):q for q in rows};d=load(O/f'{g}_direct_review.json');assert d['passed'];direct[g]=d['hits'];tot=readcsv(O/f'{g}_summary.csv')[0];p=load(O/f'{g}_pass.json');assert p['passed'];main=[r for r in rows if int(r['main'])];hr=[r for r in main if r['classification']=='interior'];inter={int(r['task'])for r in hr};eligible={int(r['task'])for r in main};unique=set();ok=set();source=set();netpairs=set();internal=set();extra=set()
  for h in direct[g]:
   j=h['task'];x=tab[g][j];orig=h['original'];person=h['expert'];bad=int(orig==35 and person==3);inside=int(x['outer_ends'])==0
   hits.append(dict(group=g,**h,tier=x['tier'],margin=x['margin'],in_main=int(j in eligible),no_endpoint=int(inside),anomaly=bad))
   if j in eligible:
    unique.add(orig)
    if not bad:
     ok.add(j);source.add(orig);netpairs.add((x['model_a'],x['model_b']))
     if inside:internal.add(j)
     if int(x['actual_new']):extra.add(j)
  assert len(unique)<=len(direct[g]);assert len(inter)==int(tot['interior']);assert len({h['task']for h in direct[g]if h['task'] in eligible})==int(tot['actual'])
  sizes=Counter(z['target']for z in hr);f=int(tot['fixed']);u=int(tot['joint']);base=int(tot['primary']);fixed_extra=f-base
  row=dict(**tot,records=rows[0]['n'],reduced=f-u,fraction=(f-u)/f if f else 0,extra_before=fixed_extra,extra_after=u-base,extra_reduction=(f-u)/fixed_extra if fixed_extra else 0,interior_disc=sizes['disc'],interior_cup=sizes['cup'],all_expert_rows=len(unique),valid_expert_tasks=len(ok),valid_expert_rows=len(source),valid_expert_pairs=len(netpairs),valid_expert_interior=len(internal),valid_expert_extra=len(extra),replication=int(len(inter)>=5 and int(tot['pairs_interior'])>=2),manual_support=int(bool(ok)),lower_propagation=0,lower_repeat=0)
  review=lines(O/f'{g}_review.jsonl');rules=Counter(r[k]for r in review if r['status']=='stable'for k in ['fixed','joint']);row.update(lower_propagation=rules['propagation'],lower_repeat=rules['repeat_integer'],lower_primary=rules['primary']);summ.append(row)
  print(g,{k:row[k] for k in ['records','flip','matched','primary','fixed','joint','fraction','extra_reduction','nontrivial','interior','interior_cup','pairs_interior','replication','valid_expert_tasks','valid_expert_interior','valid_expert_rows','valid_expert_extra','lower_repeat']})
  for target in ('disc','cup'):
   for m1,m2 in itertools.combinations(('unet','resunet','fpn','atrous'),2):
    v=[z for z in rows if (z['target'],z['model_a'],z['model_b'])==(target,m1,m2)];assert len(v)==9
    point.append(dict(group=g,structure=target,a=m1,b=m2,n=len(v),flip=sum(z['status']=='flip'for z in v),nontrivial=sum(int(z['main'])for z in v),interior=sum(int(z['task'])in inter for z in v),real=sum(int(z['task'])in ok for z in v),real_no_endpoint=sum(int(z['task'])in internal for z in v)))
 for j in range(108):
  row={key:tab['confirm'][j][key] for key in ['task','target','model_a','model_b','tier','margin']}
  for g in groups:
   z=tab[g][j];assert all(z[k]==row[k]for k in ['target','model_a','model_b','tier','margin']);row.update({g+'_'+k:z[k]for k in ('classification','main','actual','actual_interior','min_saving','max_saving','b','joint_ub')})
  cases.append(row)
 for g in groups[1:]+['all']:
  tags=['confirm',g] if g!='all' else groups;sel=lambda j,k:all(int(tab[t][j][k] or '0')for t in tags);subset=[j for j in range(108)if sel(j,'main')];common=[j for j in subset if all(tab[t][j]['classification']=='interior' for t in tags)];paired.append(dict(versus=g,matched_stable=sum(sel(j,'both')for j in range(108)),matched_main=len(subset),matched_interior=len(common),same_class=sum(len({tab[t][j]['classification']for t in tags})==1 for j in subset),matched_real=sum(sel(j,'actual')for j in subset),matched_real_no_endpoint=sum(sel(j,'actual_interior')for j in subset),ids=','.join(map(str,common))))
 print(paired);writecsv(O/'external_sensitivity.csv',summ);writecsv(O/'external_pairs.csv',point);writecsv(O/'external_changes.csv',cases);writecsv(O/'external_overlap.csv',paired)
 if hits:writecsv(O/'all_direct_hits.csv',hits)
if __name__=='__main__':{'cameras':cameras,'compare':compare}[sys.argv[1]]()

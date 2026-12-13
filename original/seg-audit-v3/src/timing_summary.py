from core3 import *
from collections import defaultdict,Counter

def timing():
 f=O/'timing_full.jsonl';assert sha(f)==load(f.with_suffix('.json'))['sha256'];rows=lines(f);assert len(rows)==1218
 by=defaultdict(list);events={s['family']+':'+str(s['task']):s for s in lines(S/'results/grid_full.jsonl')};assert len(events)==203
 for z in rows:by[(z['family'],z['task'])].append(z)
 assert len(by)==203;out=[]
 for (fam,task),samples in sorted(by.items()):
  old=events[fam+':'+str(task)];assert len(samples)==6
  row=dict(group='transfer' if fam=='transfer' else 'original',family=fam,task=task,pilot=samples[0]['pilot'],n=samples[0]['n'],triples=samples[0]['possible'],outer=old['outer'],endpoints=old['endpoint'],previous=old['interval']);status={x['status'] for x in samples};assert all(x['possible']==old['trials'] for x in samples)
  for method in ('interval','bisect'):
   cases=[x for x in samples if x['method']==method];assert sorted(x['round'] for x in cases)==[0,1,2];row[method+'_hits']=sum(x['status']=='hit' for x in cases);row[method+'_timeouts']=sum(x['status']=='timeout' for x in cases)
   for k in ['seconds','search','prep','certify','read','peak','base','process_s','volume','paths']:row[method+'_'+k]=float(np.median([x[k] for x in cases]))
  if 'timeout' not in status:
   assert len(status)==1 and len({str(x['witness']) for x in samples})==1
   assert int('hit' in status)==old['feedback']==old['interval']
  row['relative']=row['interval_seconds']/row['bisect_seconds'];row['win']=int(row['relative']<1);out.append(row)
 writecsv(O/'timing_paired.csv',out);report=[]
 for group in ['original','transfer','both']:
  for field in ('all','without_pilot','hit','miss','small','medium','large','n<200','n=244','n>244'):
   vals=[r for r in out if r['group']==group or group=='both']
   vals=[s for s in vals if dict(all=True,without_pilot=not s['pilot'],hit=s['previous'],miss=not s['previous'],small=s['triples']<100000,medium=100000<=s['triples']<1000000,large=s['triples']>=1000000,**{'n<200':s['n']<200,'n=244':s['n']==244,'n>244':s['n']>244})[field]]
   if not vals:continue
   v=lambda key:np.array([r[key] for r in vals]);n=len(vals);z=dict(group=group,subset=field,n=n,hits=int(v('previous').sum()),endpoint=int(v('endpoints').sum()),outer_empty=int((v('outer')==0).sum()),wins=int(v('win').sum()),paired_median=np.median(v('relative')),paired_p10=np.quantile(v('relative'),.1),paired_p90=np.quantile(v('relative'),.9),timeouts=int(v('interval_timeouts').sum()+v('bisect_timeouts').sum()))
   for m in ('interval','bisect'):
    x=v(m+'_seconds');z[m+'_ms']=1000*np.median(x);z[m+'_p90ms']=1000*np.quantile(x,.90);z[m+'_total_s']=x.sum();z[m+'_peak_MiB']=np.median(v(m+'_peak'))/2**20;z[m+'_max_MiB']=v(m+'_peak').max()/2**20;z[m+'_search_ms']=np.median(v(m+'_search'))*1000;z[m+'_process_ms']=np.median(v(m+'_process_s'))*1000
   z['gate']=int(z['paired_median']<=.8 and z['wins']/n>=.6 and not z['timeouts']);report.append(z)
   if field=='all':print(z)
 writecsv(O/'timing_summary.csv',report)
 order=[]
 for group in ['original','transfer']:
  for k in range(3):
   for first in ['interval','bisect','both']:
    t=[]
    for key,cases in by.items():
     if (key[0]=='transfer')!=(group=='transfer'):continue
     selected={r['method']:r for r in cases if r['round']==k}
     if first!='both' and selected[first]['rank']!=0:continue
     t.append(selected['interval']['seconds']/selected['bisect']['seconds'])
    order.append(dict(group=group,iteration=k,first=first,n=len(t),paired_median=np.median(t),fraction_faster=np.mean(np.array(t)<1)))
 writecsv(O/'timing_order.csv',order)

if __name__=='__main__':timing()

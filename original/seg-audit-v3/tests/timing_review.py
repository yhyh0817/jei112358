"""Read-only, standalone verification of matched runtime results. Does not call either competing search."""
import sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from spatial_review import V,O,S,sha,load,verify,checkpair,np,json
from collections import Counter,defaultdict

def review():
 f=O/'timing_full.jsonl';src=[json.loads(x) for x in f.read_text().splitlines()];assert len(src)==1218 and sha(f)==load(f.with_suffix('.json'))['sha256'];db=defaultdict(list);eq=Counter();checks=unique=0
 for z in src:db[(z['family'],z['task'])].append(z)
 assert len(db)==203
 for key,events in db.items():
  assert len(events)==6;assert {(q['round'],q['method']) for q in events}=={(i,m)for i in range(3) for m in ('interval','bisect')};p=V.parent/events[0]['source'];old=verify(p);first=None;states={q['status'] for q in events};assert len(states)==1 and 'timeout' not in states
  eq[('transfer' if key[0]=='transfer' else 'original')+'_'+events[0]['status']]+=1
  for x in events:
   assert old['n']==x['n'] and old['task']==x['task'];assert 0<x['seconds']<30 and x['seconds']<=x['process_s'];assert abs(sum(x[k] for k in ('prep','read','search','certify'))-x['seconds'])<1e-7
   if x['status']=='exhausted':assert x['volume']==x['possible'] and x['packet'] is None;continue
   q=V/x['packet'];assert q.is_file() and x['witness']==events[0]['witness'];checks+=1
   if first is None:
    i,c,base,j=checkpair(p,q);assert x['witness'][:3]==[*j,i];first=sha(q);unique+=1
   assert sha(q)==first
 assert checks==744 and unique==124
 result=dict(passed=True,groups=eq,files=checks,unique=unique,identical_per_problem=True,source=sha(f));print(result)
 with (O/'timing_independent.json').open('x') as w:json.dump(result,w,indent=2)
if __name__=='__main__':review()

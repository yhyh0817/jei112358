# Verification of the saved external-evaluation archive. Python -I only.
import sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from spatial_review import checkpair,sha,verify,load,Path,V,O,R,S,np,sys,json
sys.path.insert(0,str(S/'tests'));import second_endpoints as second
from public_geometry import eye
from fractions import Fraction as F
from collections import Counter

def verify_external(group):
 source=O/f'{group}_read.jsonl';assert load(source.with_suffix('.json'))['sha256']==sha(source);rows=[json.loads(z) for z in source.read_text().splitlines()];details=[json.loads(v)for v in (O/f'{group}_organizer.jsonl').read_text().splitlines()];info={v['task']:v for v in details};n=31 if group=='forus' else 305;assert len(info)==len(details)==(18 if n==31 else 108)
 data=np.load(V/'data'/f'{group}_raw.npy',mmap_mode='r');pred=np.load(V/'data'/f'{group}_pred.npy',mmap_mode='r');side=np.load(V/'data'/f'{group}_side.npy',mmap_mode='r');spec=load(O/f'{group}_input.json');assert sha(V/'data'/f'{group}_raw.npy')==spec['raw'] and sha(V/'data'/f'{group}_side.npy')==spec['side'] and sha(V/'data'/f'{group}_pred.npy')==load(O/f'{group}_predictions.json')['sha256']
 # Independently maximize the gain of a quota-preserving reassignment by sorting the global score differences.
 ss=1-2*np.random.default_rng(20261212).permutation(np.arange(n)%2);sortchecks=0
 for panel in range(12):
  refs=[]
  for block in data[panel]:
   x,_,_,y=eye(tuple(block[0].sum(0).tolist()),tuple(block[0,1].tolist()),-1,-1);refs.append((x,y))
  gap=sum(x for x,y in refs);orient=1 if gap>0 else -1;first=[orient*(p if d>0 else q) for (p,q),d in zip(refs,ss)];last=[orient*(q if d>0 else p) for (p,q),d in zip(refs,ss)];worst=sum(last)+sum(sorted(a-b for a,b in zip(first,last))[:int((ss==1).sum())]);
  for j in range(9*panel,9*panel+9):
   if j not in info:continue
   r=info[j];assert (gap==0)==(r['status']=='tie');assert gap==0 or abs(float(-worst/n)-r['max_reversal'])<1e-12
   if gap:assert (worst<-F(n*r['margin'],1000))==(r['status']=='flip')
   sortchecks+=1
 assert set(r['task']for r in rows)=={j for j,w in info.items() if w['status']=='stable'};checks=actual=endpoints=0;trace=[]
 for row in rows:
  j=row['task'];r=info[j];p=V/row['source'];assert sha(p)==r['joint']['sha256'];v=verify(p);assert v['primary']==row['b'] and row['m']==v['primary']+v['extra'];assert row['m']==r['joint']['ub'] and row['closed']==r['joint']['closed']
  if row['classification']=='simple':assert v['extra']==0;continue
  z=row['study'];assert row['b']<row['m'];assert z['total']==row['m']*(row['m']-1)//2*(n-row['m']);d=second.endpoints(p);k=d['left']['successful']+d['right']['successful'];assert z['outer_ends']<=k<=2*z['outer_ends'] and d['full']==z['total'];endpoints+=1
  if row['classification']=='interior':assert k==0 and 'interior' in z['witnesses']
  trace.append(dict(task=j,success=k,**d))
  for label,w in z['witnesses'].items():
   q=V/w['file'];assert sha(q)==w['sha256'];i,y,A,dropped=checkpair(p,q);assert i==w['added'] and dropped==w['dropped'];checks+=1
   with np.load(q) as f:
    _,lo,hi,g=eye(tuple(A[0].tolist()),tuple(y[0].tolist()),int(f['area'][i,0]),int(f['overlap'][i,0]));assert (lo<g<hi) if label=='interior' else (g in (lo,hi))
  a=row['direct']['found']
  if a:
   q=V/a['path'];assert sha(q)==a['sha256'];i,y,A,dropped=checkpair(p,q);assert i==a['added'] and dropped==a['dropped'];names=['unet','resunet','fpn','atrous'];t=int(r['target']=='cup');m0,m1=[np.unpackbits(pred[i,names.index(r[z]),t],axis=-1) for z in ('model_a','model_b')];R0=np.unpackbits(side[i,0,t],axis=-1);Y=np.unpackbits(side[i,a['expert']-2,t],axis=-1);assert np.array_equal(np.bincount((m0+2*m1+4*R0)[Y>0],minlength=8),y[0]);actual+=1
  print(group,j,'second endpoints',k,'witnesses',checks,flush=True)
 assert sortchecks==len(info) and len(rows)>0
 out=dict(passed=True,primary=len(rows),quotas=sortchecks,proofs=checks,real=actual,checked_endpoints=endpoints,detail=trace)
 with (O/f'{group}_pass.json').open('x') as w:json.dump(out,w,indent=2)
 print({k:v for k,v in out.items() if k!='detail'})
if __name__=='__main__':verify_external(sys.argv[1])


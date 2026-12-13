"""Replay real annotator decisions using the fixed-point baseline, without running V2 searches."""
from pathlib import Path
import sys,hashlib,datetime,os,csv,json,itertools,time
from fractions import Fraction as F
import numpy as np
V=Path(__file__).resolve().parents[1];O=V/'results';D=V/'data'
sys.path[:0]=[str(V/'src'),str(V.parent/'seg-audit-v2'/'tests')]
from point import Points
from second_endpoints import reconstruct

def load(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def lines(f):return [json.loads(x) for x in f.read_text(encoding='utf-8-sig').splitlines()]
def sha(f):
 with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def dice(a,b):return F(2*int((a&b).sum()),int(a.sum()+b.sum()))
def review(group):
 entries=lines(O/f'{group}_read.jsonl');jobs={q['task']:q for q in lines(O/f'{group}_organizer.jsonl')};origin='forus' if group=='forus' else 'confirm';ref=load(O/f'{origin}_source_review.json');assert ref['identical'] and ref['output']==sha(D/f'{origin}_y.npy');refy=np.load(D/f'{origin}_y.npy',mmap_mode='r');refpred=np.load(D/f'{origin}_pred.npy',mmap_mode='r');assert sha(D/f'{origin}_pred.npy')==load(O/f'{origin}_predictions.json')['sha256']
 with (O/f'{group}_inventory.csv').open(encoding='utf-8-sig')as f:items=list(csv.DictReader(f))
 ids=np.array([int(z.get('original_row',z['row']))for z in items]);n=len(ids);ini=np.random.default_rng(20261212).permutation(np.arange(n)%2);R=refy[ids,ini];Y=refy[ids,2:];X=refpred[ids];side=np.load(D/f'{group}_side.npy',mmap_mode='r');assert np.array_equal(side[:,0],R)and np.array_equal(side[:,1:],Y);assert np.array_equal(np.load(D/f'{group}_pred.npy',mmap_mode='r'),X)
 names=['unet','resunet','fpn','atrous'];report=[];hits=[];start=time.perf_counter()
 for row in entries:
  if not row['study']:continue
  j=row['task'];p=V/row['source'];r=jobs[j];t=int(r['target']=='cup');a,b=[names.index(r[k])for k in ['model_a','model_b']];z=row['direct'];d,u,hl,hu,s,W,k=reconstruct(p);assert np.array_equal(1-2*ini,s) and k==r['b'];A=np.unpackbits(X[:,a,t],axis=-1);B=np.unpackbits(X[:,b,t],axis=-1);R0=np.unpackbits(R[:,t],axis=-1);gap=[dice(x,h)-dice(y,h) for x,y,h in zip(A,B,R0)];sign=1 if sum(gap)>0 else -1;assert abs(float(sum(gap)/n)-r['mean_gap'])<1.e-12
  hidden=np.flatnonzero(~W);attempts=3*len(hidden);bank={};observed=[]
  with np.load(p)as f:area,over=f['area'][:,0],f['overlap'][:,0];original=f['base'][:,0]
  for i in hidden:
   for g,h in enumerate(np.unpackbits(Y[i,:,t],axis=-1),3):
    if area[i]!=-1 and h.sum()!=area[i]:continue
    if over[i]!=-1 and (h&R0[i]).sum()!=over[i]:continue
    value=sign*(gap[i]-dice(A[i],h)+dice(B[i],h));scaled=value*10**12;lo=scaled.numerator//scaled.denominator;hi=-((-scaled.numerator)//scaled.denominator)
    bank.setdefault(i,[]).append((g,lo,hi))
  assert attempts==z['attempts'] and sum(map(len,bank.values()))==z['eligible'];hit=0;good=set();tested=0;end=0;candidate=0;allpairs=np.array(list(itertools.combinations(np.flatnonzero(W),2)),np.int32).reshape(-1,2);first=z['found'];saved=False
  if len(hidden):
   left=Points(d[[0,1,3]],s,hu,W,k-1,True);right=Points(u[[0,2,3]],s,hl,W,k,False)
   for m in range(0,len(allpairs),384):
    pairs=allpairs[m:m+384];flags=np.empty((len(pairs),len(hidden)),np.uint8);left.ends(pairs,flags);right.ends(pairs,flags);end+=int(((flags&3)!=0).sum());candidate+=int((flags!=0).sum())
    for li,ix in np.argwhere(flags!=0):
     f,h=map(int,pairs[li]);i=int(hidden[ix])
     for g,lo,hi in bank.get(i,[]):
      tested+=1
      if not left.check(f,h,i,lo)or not right.check(f,h,i,hi):continue
      hit+=1;good.add((i,g))
      if first and first['added']==i and first['dropped']==[f,h] and first['expert']==g:
       y=np.unpackbits(Y[i,g-3,t],axis=-1);code=A[i]+2*B[i]+4*R0[i];assert np.array_equal(np.bincount(code.ravel(),minlength=8),original[i]);assert np.array_equal(np.bincount(code[y>0],minlength=8),np.load(V/first['path'])['backup'][i,0]);assert not np.array_equal(y,R0[i]) or first['same_initial'];saved=True
  assert end==row['study']['strict_ends'] and hit==z['hits'] and len(good)==z.get('distinct',0) and saved==bool(first),(j,end,hit,good,z)
  for i,g in sorted(good):hits.append(dict(task=j,row=int(i),original=int(ids[i]),expert=g,filename=items[i]['filename'],camera=items[i]['camera'],structure=r['target'],verified_source_digest=ref['source_digest_by_row'][ids[i]]))
  report.append(dict(task=j,attempts=attempts,compatible=z['eligible'],outer_point_screen=candidate,point_tests=tested,hits=hit,unique=len(good),checked_endpoints=end,first_saved=saved));print(group,j,hit,len(good),tested,round(time.perf_counter()-start,2),flush=True)
 out=dict(passed=True,group=group,cases=len(report),confirmed_pairs=len(hits),hit_tasks=sum(bool(z['hits'])for z in report),point_tests=sum(z['point_tests']for z in report),rows=report,hits=hits,seconds=time.perf_counter()-start)
 with (O/f'{group}_direct_review.json').open('x',encoding='utf8')as f:json.dump(out,f,indent=2)
 print({k:v for k,v in out.items()if k not in ('rows','hits')})
if __name__=='__main__':review(sys.argv[1])

"""One reader per public packet. No original 1/2 annotator masks are inputs."""
from core3 import *
import sweep_runner as runner
from sweep import sides,pairs_for
from outside import eye,unpack,verify,guard,floor,ceil,interval_one
from realize import loss,reconstruct
runner.V=V

def direct(v,group,j,t,a,b,path):
 # A separate, held-out library contains raw expert 3,4,5 segmentations, never the true hidden 1/2.
 side=np.load(D/f'{group}_side.npy',mmap_mode='r');pred=np.load(D/f'{group}_pred.npy',mmap_mode='r');ids=np.flatnonzero(~v['visible']);p=v['packet'];res=dict(eligible=0,attempts=len(ids)*3,triples=0,hits=0,found=None)
 if not len(ids):return res
 x=np.unpackbits(pred[:,[a,b],t],axis=-1).astype(bool);initial=np.unpackbits(side[:,0,t],axis=-1).astype(bool);pool=np.unpackbits(side[:,1:,t],axis=-1).astype(bool);codes=code(x[:,0],x[:,1],initial)
 for i in range(len(v['s'])):assert np.array_equal(np.bincount(codes[i].ravel(),minlength=8),p['base'][i,0])
 bank={};seen=set();good=set()
 for ii,i in enumerate(ids):
  for g,y in enumerate(pool[i]):
   h=int(p['area'][i,0]);o=int(p['overlap'][i,0]);sub=np.bincount(codes[i][y],minlength=8)[None]
   if h>=0 and sub.sum()!=h or o>=0 and sub[0,4:].sum()!=o:continue
   val=loss(v,i,sub);res['eligible']+=1;bank.setdefault(ii,[]).append((g+3,sub,floor(val),ceil(val)))
 if not bank:return res
 A,B=sides(v,False);pairs=pairs_for(v['visible'])
 for k in range(0,len(pairs),384):
  part=pairs[k:k+384];l=A.query(part);u=B.query(part)
  for e,ii in np.argwhere(l<=u):
   if ii not in bank:continue
   i=int(ids[ii]);f,h=map(int,part[e]);res['triples']+=1
   for g,sub,lo,hi in bank[ii]:
    seen.add((i,g))
    if l[e,ii]<=lo and hi<=u[e,ii]:
     res['hits']+=1;good.add((i,g))
     if res['found'] is None:
      dst=P/group/'direct'/path.name;cert=reconstruct(v,(f,h,i),sub,'expert',interval_one(v,f,h,i),dst);res['found']=dict(**cert,expert=g,path=str(dst.relative_to(V)),sha256=sha(dst),same_initial=int(np.array_equal(pool[i,g-3],initial[i])))
 res.update(candidates=len(seen),distinct=len(good));return res

def run(group):
 keepawake();pilot=group=='forus';freeze('external_'+group,[Path(__file__),V/'src/core3.py',S/'src/sweep_runner.py',S/'src/sweep.py',S/'cache/sweep.dll',S/'src/realize.py',S/'src/outside.py',R/'tests/public_geometry.py',D/f'{group}_side.npy',D/f'{group}_pred.npy']);assert load(O/f'{group}_review.json')['n']==(18 if pilot else 108)
 src=O/f'{group}_organizer.jsonl';assert load(src.with_suffix('.json'))['sha256']==sha(src);rows=sorted(lines(src),key=lambda z:z['task']);f=O/f'{group}_read.jsonl';finished={z['task'] for z in lines(f)} if f.exists() else set();start=time.perf_counter()
 for row in rows:
  check(40);j=row['task']
  if row['status']!='stable' or j in finished:continue
  eye.cache_clear();q=row['joint'];path=V/q['packet'];assert sha(path)==q['sha256'];stats=verify(path);v=unpack(path);W=v['visible'];m=int(W.sum());b=v['b'];assert m==q['ub'] and b==row['b']
  lb,M,k=guard(v['down'],v['up'],v['s'],floor(v['cut']),ceil(v['cut']),W,b);assert b<=lb<=m
  rec=dict(task=j,b=b,m=m,closed=q['closed'],lower=lb,source=q['packet'],classification='simple',direct={},study={})
  if m>b:
   t=int(row['target']=='cup');names=['unet','resunet','fpn','atrous'];a,b0=map(names.index,[row['model_a'],row['model_b']]);z=runner.study(v,'reader',path,group);rec['study']=z
   c='proved' if lb==m else 'endpoint' if 'endpoints' in z['witnesses'] else 'interior' if 'interior' in z['witnesses'] and not z['outer_ends'] else 'other' if z['witnesses'] else 'open';rec['classification']=c
   rec['direct']=direct(v,group,j,t,a,b0,path);assert lb<m or (not z['witnesses'] and not rec['direct']['found'])
  emit(f,rec);print('external',group,j,rec['classification'],rec['direct'].get('hits'),round(time.perf_counter()-start,1))
 assert len(lines(f))==load(O/f'{group}_organizer.json')['stable'];save(f.with_suffix('.json'),dict(n=len(lines(f)),at=now(),sha256=sha(f)))
if __name__=='__main__':run(sys.argv[1])

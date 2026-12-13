from core3 import *
from outside import unpack,eye,floor,ceil,interval_one,verify
from sweep import sides,pairs_for
from realize import ends,loss,move_path,reconstruct
from point import Points
import psutil,subprocess,random
clock=time.perf_counter

def trial(source,method,folder):
 p=Path(source);me=psutil.Process();before=me.memory_info().rss;t=clock();eye.cache_clear();v=unpack(p);W=v['visible'];b=v['b'];assert b==verify(p)['primary'];P0=pairs_for(W);ids=np.flatnonzero(~W);n=len(ids);assert b>=2
 setup=clock();trials=0;volume=0;attempts=0;skipped=0;loc=None;stop='exhausted';j=h=i=-1;pos=None;cache={};marker=0;idx=-1
 if len(ids):
  if method=='interval':A,B=sides(v,False)
  else:
   assert method=='bisect';A=Points(v['down'],v['s'],ceil(v['cut']),W,b-1,True);B=Points(v['up'],v['s'],floor(v['cut']),W,b,False)
 start=clock()
 if n:
  for off in range(0,len(P0),192):
   if clock()-t>=30:stop='timeout';break
   pairs=P0[off:off+192];volume+=len(pairs)*n
   if method=='interval':
    L=A.query(pairs);U=B.query(pairs);ok=L<=U
   else:
    ans=np.empty((len(pairs),n),np.uint8);A.ends(pairs,ans);B.ends(pairs,ans);ok=ans!=0
   skipped+=ok.size-int(ok.sum());found=None
   for u,r in np.argwhere(ok):
    if clock()-t>=30:stop='timeout';break
    j,h=map(int,pairs[u]);i=int(ids[r]);idx=(off+int(u))*n+int(r);attempts+=1
    if method=='interval':
     lo=int(L[u,r]);hi=int(U[u,r]);left=(v['down'][0,i]>=lo and v['up'][0,i]<=hi);right=(v['down'][2,i]>=lo and v['up'][2,i]<=hi)
    else:left=ans[u,r]&1;right=ans[u,r]&2
    if i not in cache:
     xy=ends(v,i);gen,sz=move_path(v,i,*xy);cache[i]=(xy,gen,sz,{})
    xy,fn,m,seen=cache[i];trials+=2
    if left or right:
     pos=0 if left else m;found=xy[0 if left else 1];break
    a,c=0,m
    for _ in range(15):
     if c-a<=1:break
     mid=(a+c)//2;trials+=1
     if mid not in seen:
      z=fn(mid);g=loss(v,i,z);seen[mid]=(floor(g),ceil(g),z)
     x,y,z=seen[mid]
     if method=='interval':less=x<lo;more=y>hi
     else:less=not A.check(j,h,i,x);more=not B.check(j,h,i,y)
     if less and more:break
     if less:a=mid
     elif more:c=mid
     else:pos=mid;found=z;break
    if found is not None:break
   if found is not None:
    stop='hit';break
   if stop=='timeout':break
 elapsed=clock();certificate=None
 if stop=='hit':
  f=Path(folder)/p.name;tri=(j,h,i);limits=interval_one(v,*tri);cert=reconstruct(v,tri,found,'v3',limits,f);assert cert['new_total']==int(W.sum())-1;certificate=[j,h,i,pos];loc=str(f.relative_to(V))
 end=clock();return dict(method=method,status=stop,seconds=end-t,read=setup-t,prep=start-setup,search=elapsed-start,certify=end-elapsed,peak=me.memory_info().peak_wset,base=before,volume=volume,possible=len(P0)*n,pruned=skipped,paths=attempts,trial_bound=trials,first_index=idx if stop=='hit' else None,witness=certificate,packet=loc)

def run(mode):
 keepawake();pilot=mode=='pilot';assert load(O/'point_unit.json')['passed'];freeze('timing_start',[Path(__file__),V/'src/core3.py',V/'src/point.py',V/'src/point.c',V/'cache/point.dll',S/'src/realize.py',S/'src/sweep.py',S/'src/outside.py',S/'cache/sweep.dll',R/'tests/public_geometry.py'])
 if not pilot:assert load(O/'timing_pilot.json')['passed']
 data=[r for r in readcsv(S/'results/local_decisions.csv') if r['scan'] in ('sweep_all','joint_public') and (not pilot or (r['scan']=='sweep_all' and int(r['pilot'])))];assert len(data)==(8 if pilot else 203);rng=random.Random(121308);f=O/f'timing_{mode}.jsonl';done=lines(f) if f.exists() else [];t=clock()
 for k in range(1 if pilot else 3):
  seq=data.copy();rng.shuffle(seq);flip=rng.randrange(2)
  for ix,r in enumerate(seq):
   check(65);path=V.parent/r['original'];order=['interval','bisect'][::(-1 if (ix+flip)%2 else 1)];items=[]
   for rank,method in enumerate(order):
    ident=dict(round=k,family=r['family'],task=int(r['task']),n=int(r['n']),pilot=int(r['pilot']),rank=rank,method=method,source=r['original']);num=k*len(data)*2+ix*2+rank
    if num<len(done):
     row=done[num];assert all(row[a]==x for a,x in ident.items());items.append(row);continue
    folder=P/f'timing_{mode}'/str(k)/method/r['family'];folder.mkdir(parents=True,exist_ok=True);tic=clock();out=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'one',str(path),method,str(folder)],text=True,capture_output=True,timeout=80)
    if out.returncode:raise RuntimeError(out.stderr)
    row={**ident,**json.loads(out.stdout),'process_s':clock()-tic};emit(f,row);items.append(row)
   a,b=items
   if 'timeout' not in (a['status'],b['status']):assert a['status']==b['status'] and a['witness']==b['witness'],(a,b)
   if pilot or ix%20==0:print(mode,k,ix,r['family'],r['task'],[(z['method'],z['status'],round(z['seconds'],4),z['paths']) for z in items],round(clock()-t,1),flush=True)
 rows=lines(f);assert len(rows)==len(data)*(2 if pilot else 6);timeout=sum(r['status']=='timeout' for r in rows);valid=0
 for r in rows:
  if r['packet']:
   src=verify(V.parent/r['source']);dst=verify(V/r['packet']);assert dst['primary']==src['primary'] and dst['extra']==src['extra']-1;valid+=1
 if pilot:assert timeout==0
 result=dict(passed=True,n=len(rows),timeouts=timeout,verified=valid,sha256=sha(f),at=now());save(O/f'timing_{mode}.json',result);print(result)
if __name__=='__main__':
 if sys.argv[1]=='one':print(json.dumps(trial(*sys.argv[2:]),default=enc))
 else:run(sys.argv[1])

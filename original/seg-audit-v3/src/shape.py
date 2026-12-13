from core3 import *
from calibration import metrics,eligible,topology,cv2
from outside import eye,unpack,verify,floor,ceil,interval_one,F
from sweep import sides,pairs_for
from realize import reconstruct,loss

def crop(R0):
 ys,xs=np.where(R0);r=np.sqrt(len(xs)/np.pi);pad=max(16,int(np.ceil(1.6*r)))
 return (slice(max(0,ys.min()-pad),min(len(R0),ys.max()+pad+1)),slice(max(0,xs.min()-pad),min(len(R0),xs.max()+pad+1))),r

def fields(r,a,b,rad):
 def signed(x):
  if not x.any() or x.all():x=r
  g=lambda v:cv2.distanceTransform(v.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  return cv2.GaussianBlur(g(x)-g(~x),(0,0),max(.8,rad*.045))
 d=signed(r);aa=signed(a)-d;bb=signed(b)-d;ys,xs=np.where(r);y,x=np.indices(d.shape,dtype=np.float32);x=(x-xs.mean())/rad;y=(y-ys.mean())/rad
 ang=np.arctan2(y,x);c=np.cos(ang);s=np.sin(ang);c2=np.cos(2*ang);s2=np.sin(2*ang);rng=np.random.default_rng(901121)
 yield d
 for j in range(1,16):
  for f in [aa,bb,(aa+bb)*.5]:yield d+f*(j/15.)
 for j in range(16):
  k=2*np.pi*j/16;q=c*np.cos(k)+s*np.sin(k);w=c2*np.cos(k)+s2*np.sin(k)
  for h in [.025,.055,.10,.20]:yield d+rad*h*q
  for h in [.04,.1]:yield d+rad*h*w
 for j in range(114):
  u,v,z,k,phi,t=rng.random(6);amp=(.045 if j%2 else .16)*rad
  yield d+u*(v*aa+(1-v)*bb)+amp*((2*z-1)+.7*(np.cos(k*6.283)*c+np.sin(k*6.283)*s)+.4*t*(np.cos(phi*6.283)*c2+np.sin(phi*6.283)*s2))

def project(d,r,h,o):
 if h<0:return d>=0
 out=np.zeros_like(r);q=d.ravel();z=out.ravel()
 for ids,size in ([(np.flatnonzero(r),o),(np.flatnonzero(~r),h-o)] if o>=0 else [(np.arange(r.size),h)]):
  if not 0<=size<=len(ids):return None
  if size:z[ids[np.argpartition(-q[ids],size-1)[:size]]]=True
 return out

def proposals(A,B,R0,base,h,o,sign,limits):
 sl,rad=crop(R0);r=R0[sl];a=A[sl];b=B[sl];C=code(a,b,r);seen=set();valid=[];n=0;ok=0
 for j,d in enumerate(fields(r,a,b,rad)):
  n+=1;z=r if j==0 and (h<0 or (int(r.sum())==h and o in (-1,h))) else project(d,r,h,o)
  if z is None or not z.any():continue
  raw=np.packbits(z).tobytes()
  if raw in seen:continue
  seen.add(raw)
  if not topology(z):continue
  ok+=1;m=metrics(np.pad(r,2),np.pad(z,2))
  if not eligible(m,limits['main']):continue
  sub=np.bincount(C[z],minlength=8);value,_,_,y=eye(tuple(base.tolist()),tuple(sub.tolist()),h,o);g=sign*(value-y)
  valid.append((floor(g),ceil(g),eligible(m,limits['strict']),sub,j,raw,m,int(np.array_equal(r,z))))
 assert n==256
 return valid,dict(templates=n,unique=len(seen),connected=ok,accepted=len(valid),strict=sum(z[2] for z in valid))

def combos(v,i,options,tri,strict):
 xs,ys=[[z for z in x if not strict or z[2]] for x in options]
 if not xs or not ys:return None
 l=np.add.outer([x[0] for x in xs],[y[0] for y in ys]);u=np.add.outer([x[1] for x in xs],[y[1] for y in ys]);
 for j,k,lo,hi in tri:
  for a,b in np.argwhere((u>=2*lo)&(l<=2*hi)):
   sol=(xs[a],ys[b]);sub=np.array([z[3] for z in sol]);g=loss(v,i,sub)
   if floor(g)>=lo and ceil(g)<=hi:return j,k,sub,sol

def expand_mask(r,z):
 sl,_=crop(r);out=np.zeros_like(r);out[sl]=np.unpackbits(np.frombuffer(z[5],np.uint8),count=r[sl].size).reshape(r[sl].shape);return out

def candidates(v,loose=False):
 ids=np.flatnonzero(~v['visible']);p=pairs_for(v['visible']);bank={};count=0;edges=0
 if len(ids):
  a,b=sides(v,loose)
  for off in range(0,len(p),384):
   pairs=p[off:off+384];low=a.query(pairs);high=b.query(pairs);mask=low<=high+int(loose);count+=int(mask.sum());edges+=int((((a.l[ids]>=low)&(b.l[ids]<=high))|((a.u[ids]>=low)&(b.u[ids]<=high))).sum())
   if not loose:
    for j,k in np.argwhere(mask):bank.setdefault(int(ids[k]),[]).append((*map(int,pairs[j]),int(low[j,k]),int(high[j,k])))
 return bank,count,edges

def controls():
 yy,xx=np.indices((96,96));R0=(xx-46)**2+(yy-46)**2<30**2;A=(xx-47)**2+(yy-46)**2<30**2;B=(xx-45)**2+(yy-46)**2<30**2;c=code(A,B,R0);h=int(R0.sum());t=np.bincount(c.ravel(),minlength=8);limits=load(O/'geometry_limits.json')[0];loose=dict(main=[0,10,0,5,10],strict=[0,10,0,5,10]);y=R0.copy();y[46,46]=0;assert not topology(y);y=R0.copy();y[0,0]=1;assert not topology(y)
 for size,inter in [(-1,-1),(h,-1),(h,h-30)]:
  q,n=proposals(A,B,R0,t,size,inter,1,loose);assert len(q)>0
  for z in q:
   Y=expand_mask(R0,z);assert np.array_equal(hist(c,Y)[1],z[3]) and topology(Y);assert size<0 or Y.sum()==h;assert inter<0 or (Y&R0).sum()==inter
  assert any(eligible(z[6],limits['main']) for z in q)
 print('shape controls passed')

def run_one(r,mode):
 path=V.parent/r['original'];tic=time.perf_counter();eye.cache_clear();v=unpack(path);p=v['packet'];assert verify(path)['primary']==v['b'];t=int(r['target']=='cup');limits=load(O/'geometry_limits.json')[t];src=[np.load(D/('pap_'+key+'.npy'),mmap_mode='r') for key in (r['model_a'],r['model_b'],'R')]
 assert np.array_equal(v['s'],1-2*nom(244));masks=[np.unpackbits(z[:,t],axis=-1).reshape(244,2,320,320).astype(bool) for z in src];A,B,R0=masks
 for i in range(244):
  for t0 in range(2):assert np.array_equal(np.bincount(code(A[i,t0],B[i,t0],R0[i,t0]).ravel(),minlength=8),p['base'][i,t0])
 bank,n,ed=candidates(v);_,n1,ed1=candidates(v,True);assert n1==int(r['relaxed_possible']) and ed1==int(r['relaxed_endpoints'])
 out=dict(scan=r['scan'],task=int(r['task']),target=r['target'],model_a=r['model_a'],model_b=r['model_b'],original=r['original'],tier=r['tier'],margin=r['margin'],pilot=int(r['pilot']),before=r['after'],n=n,slots=len(bank),endpoints=ed1,tried=0,illustrations=0,cert={},counts=[])
 for i,tri in bank.items():
  check();opts=[];out['tried']+=1
  for d in range(2):
   opts0,stats=proposals(A[i,d],B[i,d],R0[i,d],p['base'][i,d],int(p['area'][i,d]),int(p['overlap'][i,d]),v['sign'],limits);opts.append(opts0);out['counts'].append(stats)
  for label in ['main','strict']:
   if label in out['cert']:continue
   z=combos(v,i,opts,tri,label=='strict')
   if z is None:continue
   j,k,sub,sol=z;f=P/('shape_'+mode)/r['scan']/label/path.name;cert=reconstruct(v,(j,k,i),sub,'shape',interval_one(v,j,k,i),f);y=np.stack([expand_mask(R0[i,d],sol[d]) for d in range(2)]);assert np.array_equal(np.stack([hist(code(A[i,d],B[i,d],R0[i,d]),y[d])[1] for d in range(2)]),sub)
   np.savez_compressed(f.with_suffix('.shape.npz'),Y=np.packbits(y,axis=-1));out['cert'][label]=dict(**cert,path=str(f.relative_to(V)),sha256=sha(f),same=[z[7] for z in sol],template=[z[4] for z in sol],geometry=[z[6] for z in sol])
  if 'strict' in out['cert']:break
 assert 'strict' not in out['cert'] or 'main' in out['cert'];out['seconds']=time.perf_counter()-tic;return out

def run(mode):
 keepawake();freeze('shape_start',[Path(__file__),V/'protocol/geometry.md',V/'src/calibration.py',V/'src/core3.py',O/'geometry_limits.json',S/'src/sweep.py',S/'src/outside.py',S/'cache/sweep.dll',R/'tests/public_geometry.py',*sorted(D.glob('pap_*.npy'))]);pilot=mode=='pilot';controls()
 if not pilot:assert load(O/'shape_pilot_review.json')['passed']
 jobs=[r for r in readcsv(S/'results/local_decisions.csv') if r['dataset']=='pap' and r['scan'] in ('sweep_all','joint_extended') and (not pilot or r['pilot']=='1')];assert len(jobs)==(6 if pilot else 108)
 f=O/f'shape_{mode}.jsonl';prev=lines(f) if f.exists() else []
 for ix,r in enumerate(jobs):
  if ix<len(prev):assert prev[ix]['scan']==r['scan'] and prev[ix]['task']==int(r['task']);continue
  z=run_one(r,mode);emit(f,z);print(ix,z['scan'],z['task'],z['before'],z['slots'],z['tried'],list(z['cert']),round(z['seconds'],2),flush=True)
 assert any(z['tried'] for z in lines(f));save(O/f'shape_{mode}.json',dict(records=len(jobs),at=now(),sha256=sha(f)))
if __name__=='__main__':run(sys.argv[1])

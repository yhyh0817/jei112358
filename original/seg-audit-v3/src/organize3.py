"""Private organizer only. Immutable PAPILA models, Chaksu experts 1+2. Does not run external searches."""
from core3 import *
from private_more import from_counts,challenges,primaries,joint_exclude,largest
from private_price import Fixed
from public_geometry import verify,possible,eye,floor,F,D as SCALE
from concurrent.futures import ProcessPoolExecutor,as_completed
clock=time.perf_counter
MODELS=['unet','resunet','fpn','atrous'];PLAN=[(t,a,b,tier,margin) for t in (0,1) for a,b in itertools.combinations(range(4),2) for tier in range(3) for margin in (0,1,20)]

def facts(raw,tier,margin):
 n=len(raw);s=1-2*nom(n);base=raw.sum(2);Y=raw[:,:,1].copy();h=Y.sum(2) if tier else np.full((n,1),-1);o=Y[:,:,4:].sum(2) if tier==2 else np.full((n,1),-1)
 p=dict(base=base,backup=Y,area=h,overlap=o,s=s,margin_milli=np.array(margin),level=np.array(tier));scores=[eye(tuple(x[0].tolist()),tuple(y[0].tolist()),int(a[0]),int(b[0])) for x,y,a,b in zip(base,Y,h,o)]
 total=sum(z[0] for z in scores);result=dict(n=n,mean_gap=float(total/n),status='tie')
 if total==0:return result,None
 sign=1 if total>0 else -1;gain=[(z[0]-z[3])*sign for z in scores];neg,pos=[sorted((v for v,d in zip(gain,s) if d==t),reverse=True) for t in (-1,1)];amount=sum(max(F(0),x+y) for x,y in zip(neg,pos));result.update(max_reversal=float((amount-abs(total))/n))
 if amount>abs(total)+F(n*margin,1000):result['status']='flip';return result,None
 up,down=from_counts(raw,tier,margin);(l,g,u),H=up;price=np.unique(np.r_[s*g,s*u]);d=price[:,None]*s;A=np.maximum(0,u-d);r=A-np.maximum(0,g-d);base=A.sum(1);pr=np.column_stack([base,base[:,None]-np.sort(r,axis=1)[:,::-1].cumsum(1)]);idx=np.flatnonzero(pr.min(0)<=H)
 if not len(idx):result['status']='rounding';return result,None
 b=int(idx[0]);t=int(pr[:,b].argmin());fixed=np.zeros(n,bool);fixed[np.argsort(-r[t],kind='stable')[:b]]=1
 if possible(down[0][1],down[0][2],s,down[1],b-1):result['status']='rounding';return result,None
 result.update(status='stable',b=b);return result,(p,up,down,fixed)

def publish(p,W,up,down,b,locked=None,file=None):
 s=p['s'];(l,g,u),H=up;(l0,g0,u0),H0=down
 if possible(np.where(W,g0,l0),u0,s,H0,b-1):return False
 v=np.where(W,g,u);prices=np.unique(np.r_[s*v,s*u]);q=prices[:,None]*s;A=np.maximum(0,u-q);r=A-np.maximum(0,v-q)
 slack=A.sum(1)-(largest(r,b) if locked is None else r[:,locked].sum(1));j=int(slack.argmin())
 if slack[j]>H:return False
 I=np.flatnonzero(W);S0=np.zeros(len(s),bool);S0[I[np.argsort(-r[j,I],kind='stable')[:b]]]=1
 if locked is not None:S0=locked.copy()
 assert S0.sum()==b and W[S0].all();price=int(prices[j]);p0=price/SCALE
 if floor(F(p0))<price:p0=np.nextafter(p0,np.inf)
 assert floor(F(float(p0)))==price
 if file:
  pp=dict(p,S=S0,price=np.array(p0),backup=p['backup'].copy());pp['backup'][~W]=-1;file.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(file,**pp);z=verify(file);assert z['primary']==b and z['extra']==int(W.sum())-b
 return True

def begin(down,s,fixed):
 n=len(s);b=int(fixed.sum());k=b-1
 if b<2 or b==n:return fixed.copy()
 A,r,B,M=challenges(down,s,k);W=fixed|M
 if (largest(np.where(W,r,A),k)<=B).all():return W
 live=largest(np.where(W,r,A),k)>B;rr=r[live].copy();a=A[live];cap=B[live];order=np.argsort((a-rr).max(0),kind='stable');Y=np.ones(n,bool)
 for i in order:
  if W[i]:continue
  old=rr[:,i].copy();rr[:,i]=a[:,i]
  if (largest(rr,k)>cap).any():rr[:,i]=old
  else:Y[i]=False
 return Y

def setup(pack,fixed_only):
 p,up,down,S0=pack;b=int(S0.sum());n=len(S0);s=p['s']
 if b<2 or b==n:return None,None,None,b
 A,r,B,M=challenges(up,s,b-1);P0,T=primaries(down,s,b)
 if fixed_only:M=M|S0
 u=int(M.sum());lo=b
 if fixed_only:lo=u
 else:
  # Overlap upper bound gives a lower bound on total disclosure.
  sums=lambda z:np.column_stack((np.zeros(len(z),np.int64),np.sort(z,axis=1)[:,::-1].cumsum(1)))
  a,c=sums(P0[:,M]),sums(P0[:,~M])
  for q in range(min(u,b),max(-1,b-n+u-1),-1):
   if np.any(a[:,q]+c[:,b-q]>=T):lo=b+u-q;break
  else:raise ValueError('no feasible primary')
 return (A,r,B,M),P0,T,int(lo)

def optimize(pack,known,locked,path,limit=60):
 tic=clock();end=tic+limit;p,up,down,S0=pack;s=p['s'];b=int(S0.sum());n=len(s);C,P0,T,lb=setup(pack,locked);l=lb;W=known.copy();h=int(W.sum());anchor=S0 if locked else None;steps=[];stop='closed';assert l<=h
 while l<h:
  target=(l+h-1)//2;solver=Fixed(C,P0,T,b,n-target,end);ans=solver.start();steps.append(dict(target=target,excluded=ans,**solver.stats()))
  if ans is None:stop='limit';break
  if ans:l=target+1;continue
  candidate=solver.W[0].copy();assert candidate.sum()==target
  if not publish(p,candidate,up,down,b,anchor):stop='rounding';break
  W=candidate;h=target
 assert publish(p,W,up,down,b,anchor,path)
 return W,dict(analytic=lb,lb=l,ub=h,closed=int(l==h),stop=stop,seconds=clock()-tic,steps=steps,packet=str(path.relative_to(V)),sha256=sha(path))

def solve(group,j):
 check(130);eye.cache_clear();t,a,b,tier,margin=PLAN[j];raw=np.load(D/f'{group}_raw.npy',mmap_mode='r')[j//9];z,pack=facts(raw,tier,margin);row=dict(group=group,task=j,target=['disc','cup'][t],model_a=MODELS[a],model_b=MODELS[b],tier=tier,margin=margin,**z)
 if pack is None:return row
 p,up,down,fix=pack;start=begin(down,p['s'],fix);row['initial']=int(start.sum());w,row['fixed']=optimize(pack,start,True,P/group/'fixed'/f'{j}.npz');w,row['joint']=optimize(pack,w,False,P/group/'joint'/f'{j}.npz');assert row['joint']['lb']<=row['fixed']['ub'];return row

def replay(group,row):
 check(135);eye.cache_clear();j=row['task'];t,a,b,tier,margin=PLAN[j];raw=np.load(D/f'{group}_raw.npy',mmap_mode='r')[j//9];z,pack=facts(raw,tier,margin);assert z['status']==row['status'];res=dict(task=j,status=z['status'])
 if pack is None:return res
 p,up,down,fix=pack;n=len(fix);s=p['s'];q=int(fix.sum());assert q==row['b']
 for kind in ('fixed','joint'):
  v=row[kind];f=V/v['packet'];assert sha(f)==v['sha256'];src=verify(f);assert src['primary']==q and src['extra']+q==v['ub']
  with np.load(f) as a0:
   for name in p:
    if name!='backup':assert np.array_equal(a0[name],p[name])
   W=a0['backup'][:,0,0]>=0;assert np.array_equal(a0['backup'][W],p['backup'][W]);assert kind!='fixed' or np.array_equal(a0['S'],fix)
  C,P0,T,lb=setup(pack,kind=='fixed');assert lb==v['analytic'];l=v['lb'];rule='primary'
  if l>q:
   ok,d=joint_exclude(C,P0,T,q,s,l-1,seconds=2);rule='propagation'
   if ok!=True:
    solver=Fixed(C,P0,T,q,n-l+1,clock()+120);ok=solver.start();rule='repeat_integer'
   assert ok,(j,kind,l,rule)
  res[kind]=rule
 return res

def run(group,stage,workers):
 keepawake();pilot=group=='forus';assert pilot or load(O/'forus_pass.json')['passed'];assert load(O/f'{group}_input.json')['passed'];freeze('organizer_'+group,[Path(__file__),V/'src/core3.py',R/'tests/public_geometry.py',R/'tests/private_pack.py',R/'tests/private_price.py',R/'tests/private_more.py',D/f'{group}_raw.npy'])
 f=O/f'{group}_{stage}.jsonl';done=lines(f) if f.exists() else [];ids={r['task'] for r in done};assert len(ids)==len(done);seq=[j for j,(t,a,b,level,m) in enumerate(PLAN) if (not pilot or (a,b)==(0,1)) and j not in ids];tic=clock()
 if stage=='review':data={r['task']:r for r in lines(O/f'{group}_organizer.jsonl')};assert len(data)==(18 if pilot else 108)
 with ProcessPoolExecutor(workers) as pool:
  work=[pool.submit(solve,group,j) if stage=='organizer' else pool.submit(replay,group,data[j]) for j in seq]
  for k,job in enumerate(as_completed(work)):
   row=job.result();emit(f,row);print(group,stage,len(done)+k+1,row['task'],row['status'],row.get('b',''),[row[x].get('ub') for x in ('fixed','joint') if isinstance(row.get(x),dict)],round(clock()-tic,2),flush=True)
 rows=lines(f);assert len(rows)==(18 if pilot else 108);ok=sum(r['status']=='stable' for r in rows);res=dict(n=len(rows),stable=ok,sha256=sha(f),at=now());save(f.with_suffix('.json'),res);print(res)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))

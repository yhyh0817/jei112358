"""Single-reference geometry check with the same V3 thresholds and model outputs."""
from core3 import *
from shape import controls, proposals, expand_mask, candidates, unpack, verify, eye, reconstruct, interval_one

def export(g):
 assert load(O/f'{g}_pass.json')['passed'] and load(O/f'{g}_direct_review.json')['passed']
 src=D/f'{g}_side.npy';assert sha(src)==load(O/f'{g}_input.json')['side'];path=D/f'{g}_initial.npy';ref=np.load(src,mmap_mode='r')[:,0]
 with path.open('xb') as h:np.save(h,ref)
 writecsv(O/f'{g}_spatial_jobs.csv',[{k:r[k]for k in ['task','target','model_a','model_b','tier','margin','packet','classification','outer','outer_ends','strict','strict_ends']}for r in readcsv(O/f'{g}_cases.csv')if r['main']=='1'])
 print('exported initial references',g,len(ref),sha(path))

def process(g,jobs,pred,ini,r,lim):
 eye.cache_clear();path=V/r['packet'];p0=verify(path);v=unpack(path);p=v['packet'];assert p0['primary']==v['b'] and p0['extra']>0 and p0['n']==len(ini);t=int(r['target']=='cup');names=['unet','resunet','fpn','atrous'];i1,i2=[names.index(r[k]) for k in ('model_a','model_b')]
 R0=np.unpackbits(ini[:,t],axis=-1).astype(bool);A=np.unpackbits(pred[:,i1,t],axis=-1).astype(bool);B=np.unpackbits(pred[:,i2,t],axis=-1).astype(bool)
 for i in range(len(A)):assert np.array_equal(np.bincount(code(A[i],B[i],R0[i]).ravel(),minlength=8),p['base'][i,0]);assert R0[i].any()
 bank,n,ed=candidates(v);_,n1,ed1=candidates(v,True);assert [n,ed,n1,ed1]==[int(r[key])for key in ('strict','strict_ends','outer','outer_ends')]
 out=dict(group=g,task=int(r['task']),source=r['packet'],target=r['target'],model_a=r['model_a'],model_b=r['model_b'],tier=int(r['tier']),margin=int(r['margin']),before=r['classification'],outer_endpoints=ed1,strict_count=n,slots=len(bank),tried=0,counts=[],cert={})
 for i,tri in bank.items():
  check();out['tried']+=1;opts,stats=proposals(A[i],B[i],R0[i],p['base'][i,0],int(p['area'][i,0]),int(p['overlap'][i,0]),v['sign'],lim[t]);out['counts'].append(stats)
  for lab in ('main','strict'):
   if lab in out['cert']:continue
   found=next(((a,b,u) for a,b,L,H in tri for u in opts if (lab=='main' or u[2]) and u[0]>=L and u[1]<=H),None)
   if found is None:continue
   j,h,u=found;y=expand_mask(R0[i],u);sub=u[3][None];assert np.array_equal(hist(code(A[i],B[i],R0[i]),y)[1],u[3]);dest=P/g/'geometry'/lab/path.name;cert=reconstruct(v,(j,h,i),sub,'shape',interval_one(v,j,h,i),dest);sh=dest.with_suffix('.shape.npz')
   with sh.open('xb') as f:np.savez_compressed(f,Y=np.packbits(y,axis=-1))
   out['cert'][lab]=dict(**cert,packet=str(dest.relative_to(V)),sha256=sha(dest),mask_sha256=sha(sh),template=u[4],metrics=u[6],same=u[7])
  if 'strict' in out['cert']:break
 assert 'strict' not in out['cert'] or 'main'in out['cert'];return out

def run(g):
 keepawake();assert g in ('forus','confirm','screened');assert g=='forus' or load(O/'forus_spatial_review.json')['passed'];controls();jfile=O/f'{g}_spatial_jobs.csv';jobs=readcsv(jfile);assert len(jobs)=={'forus':3,'confirm':50}.get(g,len(jobs));ref=D/f'{g}_initial.npy';predpath=D/f'{g}_pred.npy';freeze('single_geometry_'+g,[Path(__file__),V/'src/shape.py',V/'src/calibration.py',V/'tests/spatial_review.py',V/'tests/single_review.py',V/'protocol/extension.md',O/'geometry_limits.json',ref,predpath,jfile,S/'src/sweep.py',S/'cache/sweep.dll',S/'src/realize.py',S/'src/outside.py',R/'tests/public_geometry.py'])
 pred=np.load(predpath,mmap_mode='r');ini=np.load(ref,mmap_mode='r');lim=load(O/'geometry_limits.json');f=O/f'{g}_spatial.jsonl';done=lines(f) if f.exists() else [];start=time.perf_counter()
 for ix,r in enumerate(jobs):
  if ix<len(done):assert done[ix]['task']==int(r['task']);continue
  q=process(g,jobs,pred,ini,r,lim);emit(f,q);print(g,ix,q['task'],q['before'],q['tried'],list(q['cert']),round(time.perf_counter()-start,1),flush=True)
 rows=lines(f);assert len(rows)==len(jobs) and sum(z['tried']for z in rows)>0;save(f.with_suffix('.json'),dict(at=now(),n=len(rows),sha256=sha(f)))
if __name__=='__main__':{'export':export,'run':run}[sys.argv[2]](sys.argv[1])

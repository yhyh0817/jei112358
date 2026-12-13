"""Use -I. Reads spatial side information and certificates. No import of proposal generator or search code."""
import json,sys,os,hashlib,csv
from pathlib import Path
import numpy as np,cv2
from scipy import ndimage as nd
V=Path(__file__).resolve().parents[1];O=V/'results';S=V.parent/'seg-audit-v2';R=V.parent/'seg-audit';sys.path.insert(0,str(R/'tests'))
from public_geometry import verify
cv2.setNumThreads(1)
def load(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def checkpair(p,q):
 old=verify(p);new=verify(q);assert old['primary']==new['primary'] and old['extra']==new['extra']+1
 with np.load(p) as a,np.load(q) as b:
  for name in ('s','base','area','overlap','level','margin_milli'):assert np.array_equal(a[name],b[name])
  v=a['backup'];w=b['backup'];X=v[:,0,0]>=0;Y=w[:,0,0]>=0;assert (X&~Y).sum()==2 and (~X&Y).sum()==1 and np.array_equal(v[X&Y],w[X&Y]);i=int(np.where(~X&Y)[0][0]);return i,w[i],a['base'][i],list(map(int,np.flatnonzero(X&~Y)))
def scores(r,h):
 r=np.pad(r,1);h=np.pad(h,1);assert nd.label(h)[1]==1 and nd.label(~h,structure=np.ones((3,3)))[1]==1
 def contour(mask):return mask^nd.binary_erosion(mask)
 a,b=contour(r),contour(h);d=max(np.percentile(nd.distance_transform_edt(~a)[b],95),np.percentile(nd.distance_transform_edt(~b)[a],95))
 def shape(x):
  polygons=cv2.findContours(x.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0];return sum(np.linalg.norm(np.diff(u[:,0,:],axis=0,append=u[:1,0,:]),axis=1).sum() for u in polygons)/np.sqrt(x.sum())
 return [2*(r&h).sum()/(r.sum()+h.sum()),d/np.sqrt(r.sum()/np.pi),h.sum()/r.sum(),shape(h),shape(r)]
def shape_review(mode):
 f=O/f'shape_{mode}.jsonl';assert load(f.with_suffix('.json'))['sha256']==sha(f);rows=[json.loads(x) for x in f.read_text().splitlines()];limits=load(O/'geometry_limits.json');n=images=0
 for r in rows:
  for label,z in r['cert'].items():
   t=int(r['target']=='cup');q=V/z['path'];assert sha(q)==z['sha256'];i,counts,bases,dropped=checkpair(V.parent/r['original'],q);assert i==z['added'] and dropped==z['dropped'];y=np.unpackbits(np.load(q.with_suffix('.shape.npz'))['Y'],axis=-1).astype(bool)
   a,b,r0=[np.unpackbits(np.load(V/'data'/('pap_'+m+'.npy'),mmap_mode='r')[2*i:2*i+2,t],axis=-1).astype(bool) for m in [r['model_a'],r['model_b'],'R']]
   for j in range(2):
    code=a[j].astype(int)+2*b[j]+4*r0[j];assert np.array_equal(np.bincount(code.flatten(),minlength=8),bases[j]);assert np.array_equal(np.bincount(code[y[j]],minlength=8),counts[j]);m=scores(r0[j],y[j]);v=limits[t][label];assert np.allclose(m,z['geometry'][j],atol=2e-6,rtol=1e-6),(m,z['geometry'][j]);assert m[0]>=v[0]-1e-8 and m[1]<=v[1]+1e-7 and v[2]<=m[2]<=v[3] and m[3]<=max(m[4],v[4])+1e-6;images+=1
   n+=1
 out=dict(passed=True,rows=len(rows),certificates=n,eye_masks=images,input_sha256=sha(f));print(out)
 with (O/f'shape_{mode}_review.json').open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':shape_review(sys.argv[1])

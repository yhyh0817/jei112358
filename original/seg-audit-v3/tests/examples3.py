"""Read-only two-case demonstration. No learning, search library, private table or raw ZIP."""
import sys,pathlib
from fractions import Fraction as F
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from spatial_review import V,S,O,checkpair,verify,sha,load,scores,np,json
sys.path.insert(0,str(S/'tests'));from second_endpoints import endpoints
from public_geometry import eye

def check(j):
 assert j in (27,33);real=j==27;path=V/'packets'/'confirm';p=path/'joint'/f'{j}.npz';q=(path/'direct' if real else path/'geometry'/'strict')/f'{j}.npz'
 i,z,A,drop=checkpair(p,q);a,b=verify(p),verify(q);assert (i,drop,a['primary'],a['extra'])==((47,[104,156],239,4)if real else(66,[41,63],151,6));assert a['n']==b['n']==305 and a['margin']==b['margin']==0
 x=np.load(V/'data/confirm_pred.npy',mmap_mode='r');M,N=np.unpackbits(x[i,[1,2],0],axis=-1);r=np.unpackbits(np.load(V/'data/confirm_initial.npy',mmap_mode='r')[i,0],axis=-1);assert int(np.random.default_rng(20261212).permutation(np.arange(305)%2)[i])==1
 if real:y=np.unpackbits(np.load(V/'data/confirm_side.npy',mmap_mode='r')[i,1,0],axis=-1)
 else:y=np.unpackbits(np.load(q.with_suffix('.shape.npz'))['Y'],axis=-1)
 c=M+2*N+4*r;assert np.array_equal(np.bincount(c.ravel(),minlength=8),A[0])and np.array_equal(np.bincount(c[y>0],minlength=8),z[0])
 with np.load(q)as f:
  h,o=int(f['area'][i,0]),int(f['overlap'][i,0]);before,lo,hi,after=eye(tuple(A[0].tolist()),tuple(z[0].tolist()),h,o);assert lo<after<hi;assert (h,o)==((-1,-1) if real else (2563,2541))
 if not real:
  a1,d,ar,per,p0=scores(r.astype(bool),y.astype(bool));v=load(O/'geometry_limits.json')[0]['strict'];assert a1>=v[0] and d<=v[1] and v[2]<=ar<=v[3] and per<=max(v[4],p0);assert int((r&y).sum())==2541 and y.sum()==2563
 ep=endpoints(p);k=ep['left']['successful']+ep['right']['successful'];assert (k>0)==real;assert ep['full']==(1822986 if real else 1812408)
 return dict(task=j,origin='expert_3'if real else 'generated_strict',primary=a['primary'],old=a['primary']+a['extra'],shorter=b['primary']+b['extra'],remove=drop,insert=i,replacements=ep['full'],relaxed_endpoint_hits=k,initial_pixels=int(r.sum()),replacement_pixels=int(y.sum()),intersection=int((r&y).sum()),dice=float(2*(r&y).sum()/(r.sum()+y.sum())),score_change=float(before-after))
if __name__=='__main__':
 for j in (27,33):print(json.dumps(check(j)),flush=True)

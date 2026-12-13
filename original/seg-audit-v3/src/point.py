from core3 import *
import ctypes as ct
api=ct.CDLL(str(V/'cache/point.dll'));N=ct.c_int
I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');Z=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');U=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
api.passes.argtypes=[N,N,N,Z,Z,Z,N,N,N,ct.c_int64];api.passes.restype=N
api.endpoints.argtypes=[N,N,N,Z,Z,Z,N,I,N,I,U];api.endpoints.restype=N
class Points:
 def __init__(self,tri,s,H,W,k,low):
  n=len(s);assert 0<k<n and np.all(np.abs(tri)<=3*10**12) and n<=10000 and abs(H)<10**17
  lo,truth,hi=tri;d=lo if low else hi;y=np.where(W,truth,d);p=np.unique(np.r_[s*y,s*d,s*hi,-3*10**12,3*10**12]);m=len(p)
  x=p[:,None]*s;u=np.maximum(hi-x,0);need=u.sum(1)-H;v=u-np.maximum(0,y-x);back=u-np.maximum(0,d-x)
  idx=np.argsort(-v,axis=1,kind='stable');rs=np.take_along_axis(v,idx,axis=1);order=np.argsort(need-rs[:,:k].sum(1),kind='stable')
  inv=np.empty_like(idx);inv[np.arange(m)[:,None],idx]=np.arange(n);start=max(0,k-2);end=min(n,k+3);rows=np.full((m,13),-1,np.int64)
  rows[:,0]=p;rows[:,1]=need;rows[:,2]=rs[:,:start].sum(1);rows[:,3:3+end-start]=idx[:,start:end];rows[:,8:8+end-start]=rs[:,start:end]
  buf=np.stack([inv,v,back],axis=-1)[order].transpose(1,0,2)
  self.args=(m,k,int(low),rows[order].copy(),buf.copy(),np.column_stack([lo,hi,s]).astype('int64'));self.id=np.flatnonzero(~W).astype(np.int32)
 def check(self,j,h,i,x):return bool(api.passes(*self.args,j,h,i,int(x)))
 def ends(self,pairs,out):
  assert out.shape==(len(pairs),len(self.id));assert not api.endpoints(*self.args,len(pairs),pairs,len(self.id),self.id,out)

def unit():
 from public_geometry import possible
 rng=np.random.default_rng(131226);count=flags=0
 for t in range(185):
  n=4+t%10;k=rng.integers(2,n);s=rng.permutation(np.arange(n)%2*2-1);W=rng.permutation(np.arange(n)<(2+t%(n-2)));l=rng.integers(-9,6,n);u=l+rng.integers(0,12,n);g=rng.integers(l,u+1);H=int(rng.integers(-2,4*n));tri=np.array([l,g,u]);pairs=np.array(list(itertools.combinations(np.where(W)[0],2)),np.int32);I=np.flatnonzero(~W);out=np.empty((len(pairs),len(I)),np.uint8)
  a=Points(tri,s,H,W,k-1,True);b=Points(tri,s,H,W,k,False);a.ends(pairs,out);b.ends(pairs,out)
  for ia,(j,h) in enumerate(pairs):
   for ib,i in enumerate(I):
    if ia*len(I)+ib>10 and rng.random()>.1:continue
    mask=W.copy();mask[[j,h]]=False;low=np.where(mask,g,l);high=np.where(mask,g,u);ok=[]
    for x in (l[i],g[i],u[i]):
     low[i]=high[i]=x;r=not possible(low,u,s,H,k-1);z=possible(high,u,s,H,k)
     assert a.check(j,h,i,x)==r and b.check(j,h,i,x)==z,(t,j,h,i,x);count+=2;ok.append((r,z))
    decision=0
    if ok[2][0] and ok[0][1]:decision=int(ok[0][0])+2*int(ok[2][1]) or 4
    assert decision==out[ia,ib],(t,decision,out[ia,ib]);flags+=1
 result=dict(tables=185,point_checks=count,endpoint_checks=flags,passed=True);print(result);save(O/'point_unit.json',result)
if __name__=='__main__':unit()

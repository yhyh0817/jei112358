"""All possible insertions after a deletion pair. Exact inclusive intervals on the given grid."""
from outside import *
import os,ctypes as ct,itertools,time,json
from pathlib import Path
V=Path(os.environ['V2']);OUT=V/'results';clock=time.perf_counter
lib=ct.CDLL(str(V/'cache/sweep.dll'));Z=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');I=ct.c_int;PI=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
lib.sweep.argtypes=[I,I,I,I,Z,Z,I,PI,I,PI,Z,Z,Z,Z];lib.sweep.restype=I
class Sweep:
    def __init__(self,tri,s,H,W,k,lower):
        tri=np.ascontiguousarray(tri,dtype=np.int64);l,g,u=tri;self.n=n=len(s);self.k=k;self.lower=lower;self.l=l;self.u=u;self.s=s=np.ascontiguousarray(s,np.int64)
        assert np.all((s==-1)|(s==1)) and np.max(np.abs(tri))<=3*D and abs(H)<10**17 and len(s)<=10000 and 0<k<n
        y=np.where(W,g,l if lower else u);back=l if lower else u;assert np.all((l<=y)&(y<=u))
        p=np.unique(np.r_[u*s,y*s,back*s,-3*D,3*D]);self.m=m=len(p);A=np.maximum(0,u-p[:,None]*s);r=A-np.maximum(0,y-p[:,None]*s);rep=A-np.maximum(0,back-p[:,None]*s)
        args=np.argsort(-r,axis=1,kind='stable');rank=np.empty_like(args);rank[np.arange(m)[:,None],args]=np.arange(n);sorted_r=np.take_along_axis(r,args,axis=1)
        self.rows=rows=np.full((m,13),-1,np.int64);rows[:,0]=p;rows[:,1]=A.sum(1)-int(H);start=max(0,k-2);end=min(k+3,n);rows[:,2]=sorted_r[:,:start].sum(1)
        for w in range(end-start):rows[:,3+2*w]=args[:,start+w];rows[:,4+2*w]=sorted_r[:,start+w]
        self.cells=np.ascontiguousarray(np.stack([rank.T,r.T,rep.T],axis=-1),np.int64)
        self.ids=ids=np.flatnonzero(~W).astype(np.int32);ix=np.argsort(u[ids],kind='stable');self.lookup=ids[ix];self.reverse=np.argsort(ix);assert len(ids)
    def query(self,pairs):
        q=np.ascontiguousarray(pairs,np.int32);assert q.ndim==2 and q.shape[1]==2;z=np.empty((len(q),len(self.ids)),np.int64)
        ans=lib.sweep(self.n,self.m,self.k,int(self.lower),self.rows,self.cells,len(q),q,len(self.ids),self.lookup,self.l,self.u,self.s,z);assert ans==0,ans
        return z[:,self.reverse]

def sides(v,loose=False):
    l,h=(('up','down') if loose else ('down','up'));lh,hh=(floor,ceil) if loose else (ceil,floor)
    return Sweep(v[l],v['s'],lh(v['cut']),v['visible'],v['b']-1,True),Sweep(v[h],v['s'],hh(v['cut']),v['visible'],v['b'],False)

def pairs_for(W,stop=None):
    return np.array(list(itertools.islice(itertools.combinations(np.flatnonzero(W),2),stop)),np.int32)

def expand(pairs,I):
    return np.column_stack((np.repeat(pairs,len(I),axis=0),np.tile(I,len(pairs)))).astype(np.int32)

def matched_ref(block,triples,tri,lower):
    raw=block.thresholds(triples);l,_,u=tri;ids=triples[:,2]
    if lower:return np.where(raw>=u[ids],INF,np.maximum(raw+1,l[ids]))
    return np.where(raw<l[ids],-INF,np.minimum(raw,u[ids]))

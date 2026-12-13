from common4 import *
import rank_swap as rs, sweep as sw
from outside import unpack,interval_one,verify,ceil,floor,D,INF,eye
from sweep import expand,matched_ref,pairs_for,sides,Sweep
from rank_swap import tables
# Both historical C translation units and the new comparator in the same library.
dll=ct.CDLL(str(T/'bin/all.dll'))
dll.repeated.argtypes=rs.C.repeated.argtypes;dll.repeated.restype=ct.c_int
for f in [dll.sweep,dll.cached]:f.argtypes=sw.lib.sweep.argtypes;f.restype=ct.c_int
rs.C=dll;sw.lib=dll
corefiles=[T/'src'/x for x in ['common4.py','kernels4.py','cached.c']]+[T/'bin/all.dll',T/'setup.ps1',T/'build.ps1',P/'locked.json',R/'tests/public_geometry.py']+[S/'src'/x for x in ['outside.py','sweep.py','rank_swap.py','sweep.c','swap.c']]
def cached(t,pairs):
    q=np.ascontiguousarray(pairs,np.int32);assert q.ndim==2 and q.shape[1]==2;z=np.empty((len(q),len(t.ids)),np.int64)
    ret=dll.cached(t.n,t.m,t.k,int(t.lower),t.rows,t.cells,len(q),q,len(t.ids),t.lookup,t.l,t.u,t.s,z);assert ret==0,ret
    return z[:,t.reverse]
def direct(t,pairs,tri):
    l,g,u=tri; W=t[0];s,H,k,lower=t[1:];back=l if lower else u
    obj=rs.Rank(np.where(W,g,back),u,s,H,k,back)
    return matched_ref(obj,expand(pairs,np.flatnonzero(~W)),tri,lower).reshape(len(pairs),-1)
def verify_core():lock('kernels',corefiles)
def sha_out(x,y):
    h=hashlib.sha256()
    for a in (x,y):h.update(np.ascontiguousarray(a,np.int64))
    return h.hexdigest()

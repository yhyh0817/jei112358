"""Batched public swap intervals. Exact on the two rounded problems."""
from outside import *
import os,ctypes as ct
C=ct.CDLL(str(Path(os.environ['V2'])/'cache/swap.dll'))
Z=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');I=ct.c_int;PI=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
C.repeated.argtypes=[I,I,I,Z,Z,Z,ct.c_int64,I,PI,Z,I];C.repeated.restype=I
class Rank:
    def __init__(self,y,u,s,H,k,backup):
        n=len(y);assert 0<k<n and np.all(np.abs(y)<=3*D) and np.all(y<=u) and np.all(np.abs(u)<=3*D)
        p=np.unique(np.r_[y*s,u*s,backup*s,-3*D,3*D]);A=np.maximum(0,u-p[:,None]*s);r=A-np.maximum(0,y-p[:,None]*s);total=A.sum(1);order=np.argsort(-r,axis=1,kind='stable');sorted_r=np.take_along_axis(r,order,axis=1);rank=np.empty_like(order);rank[np.arange(len(p))[:,None],order]=np.arange(n)
        repl=A-np.maximum(backup-p[:,None]*s,0);z=sorted_r[:,:k].sum(1);slack=total-z-H-1;prefix=sorted_r[:,:max(0,k-3)].sum(1)
        ix=np.argsort(slack,kind='stable');self.data=np.ascontiguousarray(np.column_stack((p,total,prefix,r,rank,order,repl))[ix],np.int64)
        self.k=k;self.n=n;self.H=int(H);self.u=np.ascontiguousarray(u,np.int64);self.s=np.ascontiguousarray(s,np.int64)
        self.r=r;self.replace=repl;self.slack=slack;self.next=sorted_r[:,k];self.kth=sorted_r[:,k-1]
    def thresholds(self,triples,reject=False):
        v=np.ascontiguousarray(triples,np.int32);assert v.ndim==2 and v.shape[1]==3;ret=np.empty(len(v),np.int64)
        res=C.repeated(self.n,len(self.data),self.k,self.data,self.u,self.s,self.H,len(v),v,ret,int(reject));assert res==0,res
        return ret
    def candidates(self,W):
        # A removed paid j can only increase the best k savings on the low side. Removing hidden i
        # from those savings can recover at most its *original* marginal, since kth+1 cannot fall.
        assert self.slack.min()>=0 and np.all(self.replace>=self.r)
        J=np.flatnonzero(W);I=np.flatnonzero(~W);out=np.zeros((len(W),len(I)),bool)
        harm=self.replace[:,J]-np.maximum(self.r[:,J],self.kth[:,None])-self.slack[:,None]
        repair=self.r[:,I]-self.next[:,None]
        for t,j in enumerate(J):
            invalid=np.flatnonzero(harm[:,t]>0)
            if not len(invalid):out[j]=True;continue
            # The full test follows. Price-specific necessary checks can stop on the empty set.
            pick=invalid[np.argsort(-harm[invalid,t],kind='stable')];mask=np.ones(len(I),bool)
            for a in range(0,len(pick),48):
                q=pick[a:a+48];mask&=(repair[q]>=harm[q,t,None]).all(0)
                if not mask.any():break
            out[j]=mask
        return I,out

def tables(v):
    W=v['visible'];s=v['s'];b=v['b'];l,g,u=v['down'];lo=Rank(np.where(W,g,l),u,s,ceil(v['cut']),b-1,l)
    l,g,u=v['up'];hi=Rank(np.where(W,g,u),u,s,floor(v['cut']),b,u)
    return lo,hi


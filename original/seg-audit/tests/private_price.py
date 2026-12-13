"""Independent post-hoc packing bound with exact fixed-cardinality checks.
No assumption that a numerical LP is solved correctly: all pruning is checked on integers.
"""
from private_pack import *
from private_more import remaining
from collections import OrderedDict

def project(X,D,h):
    # Some row must hold. Use both endpoints of the h-th order statistic interval to
    # center each row, retain nonnegative costs for selecting AND omitting a bit.
    n=X.shape[1];assert 0<h<n
    ordered=np.partition(X,[h-1,h],axis=1);slack=D-ordered[:,:h].sum(1);keep=slack>=0
    if not keep.any():return None
    X=X[keep];slack=slack[keep];ordered=ordered[keep];out=[]
    for t in (h-1,h):
        d=X-ordered[:,t,None];pos=normalize(np.maximum(0,d),slack[:,None]).min(0);neg=normalize(np.maximum(0,-d),slack[:,None]).min(0);assert (pos*neg==0).all()
        out.append(np.r_[pos-neg,RHS-neg.sum()])
    return np.array(out)

def attack_projection(a,r,B,k,free,h):
    # The critical value can always be chosen among true and optimistic savings, including ties.
    lo,hi=np.partition(r,-k)[-k],np.partition(a,-k)[-k];ts=np.unique(np.r_[a,r]);t=ts[(ts>=lo)&(ts<=hi)][:,None]
    cost=B-k*t[:,0]-np.maximum(0,r-t).sum(1);m=np.maximum(0,a[free]-t)-np.maximum(0,r[free]-t)
    return project(m,cost,h)

def score(A,h,mandatory,forbid,lam):
    # Check a nonnegative integer combination independent of the optimization engine.
    assert len(lam)==len(A) and (lam>=0).all();assert (np.abs(A[:,:-1])<=MAX).all() and (np.abs(A[:,-1])<=MAX*(A.shape[1]+1)).all()
    assert int(lam.sum())*MAX*(A.shape[1]+1)<2**62
    vec=lam@A;cost=vec[:-1];free=np.flatnonzero(~(mandatory|forbid));q=h-int(mandatory.sum());s=np.sort(cost[free]);rem=int(vec[-1])-int(cost[mandatory].sum())-int(s[:q].sum())
    if rem<0:return True,None,None
    assert 0<q<len(free)
    take=mandatory.copy();no=forbid.copy();take[free]=s[q]-cost[free]>rem;no[free]=cost[free]-s[q-1]>rem
    return False,take,no

class Fixed:
    def __init__(self,C,P,T,b,h,deadline,verbose=False):
        self.time=deadline;self.v=verbose;self.base=Packed(C,P,T,b,deadline);self.h=h;self.free=np.flatnonzero(~self.base.F);self.n=len(self.free);self.perms=OrderedDict();self.W=None
        self.nodes=self.calls=self.splits=self.branches=self.forces=0;self.t0=time.perf_counter();self.core=None;self.pp={};self.count=0
    def root(self):
        B=self.base;h=self.h;I=self.free;out=[]
        for j in range(len(B.B)):
            q=attack_projection(B.A[j],B.R[j],B.B[j],B.k,I,h)
            if q is None:return False
            out.extend(q)
        self.core=np.unique(np.array(out,np.int64).reshape(-1,self.n+1),axis=0);self.core=self.core[self.core[:,:-1].max(1)>self.core[:,:-1].min(1)]
        if self.v:print('projected',h,'out of',len(I),'attack rows',len(self.core),round(time.perf_counter()-self.t0,3))
        return True
    def primary(self,l,r):
        if (l,r)in self.pp:return self.pp[l,r]
        B=self.base;P=B.P[l:r];T=B.T[l:r];rank=B.rank[l:r];rows=[];n=B.n
        offsets=list(range(0,min(n-B.b+1,10)))+[11,14,18,24,32,40,52,65,75,90,110,135,170,210,250,290,355]
        if r==l+1:offsets=list(range(min(self.h+1,n-B.b+1)))
        for j in offsets+[-1]:
            if B.b+j>n:continue
            t=rank[:,B.b+j-1] if j>=0 else np.zeros(len(P),np.int64);weights=np.maximum(P-t[:,None],0);cap=weights.sum(1)+B.b*t-T;coeff=weights[:,self.free]
            if r==l+1:
                if j>=0 and j>0 and rank[0,B.b+j-2]==t[0]:continue
                if np.partition(coeff[0],self.h-1)[:self.h].sum()>cap[0]:return None
                rows.append(np.r_[normalize(coeff[0],cap[0]),RHS])
            else:
                proj=project(coeff,cap,self.h)
                if proj is None:return None
                rows.extend(proj)
        mat=np.unique(np.array(rows),axis=0);self.pp[l,r]=mat;return mat
    def candidate(self,x,m,z,l,r,limit=5):
        B=self.base;I=self.free;F=np.flatnonzero(B.F);v=x.copy();v[m]=2;v[z]=-1;order=np.argsort(-v,kind='stable');hidden=I[order[:self.h]];W=np.ones(B.n,bool);W[hidden]=False
        good,diff=B.evaluate(W,l,r)
        if good:self.W=B.witness;return -1
        if not len(diff) or not (diff>0).any():return 0
        perm=np.r_[I[order],F];n=0
        # Most violated ranks differ between the absolute and scaled tests.
        cand=list(dict.fromkeys(np.r_[np.argsort(-diff/(B.gap+1))[:limit],np.argsort(-diff)[:limit]].tolist()))
        for j in cand:
            if diff[j]<=0:continue
            d=marginal(B.A[j],B.R[j],B.k,perm)[I];row=np.r_[normalize(d,B.gap[j]),RHS];key=row.tobytes()
            if key in self.perms:self.perms.move_to_end(key);continue
            if row[:-1]@x<=RHS+1.e-6:continue
            self.perms[key]=row;n+=1
        while len(self.perms)>125:self.perms.popitem(last=False)
        return n
    def solve(self,l,r,forced,absent,depth=0):
        if time.perf_counter()>=self.time:return None
        self.nodes+=1;B=self.base;I=self.free;n=self.n;h=self.h;absent=absent|B.fixed[l:r].all(0)[I]
        if (forced&absent).any() or n-absent.sum()<h or forced.sum()>h:return True
        pri=self.primary(l,r)
        if pri is None:return True
        base=np.vstack([pri,self.core]);x=None
        for step in range(18):
            if time.perf_counter()>=self.time:return None
            if (forced&absent).any() or n-absent.sum()<h or forced.sum()>h:return True
            if n-absent.sum()==h or forced.sum()==h:
                x=(~absent if n-absent.sum()==h else forced).astype(float);return self.candidate(x,forced,absent,l,r)!=-1
            A=np.vstack([base,*self.perms.values()]) if self.perms else base
            # Exact, row-wise implications. At least one free choice remains on both sides.
            J=np.flatnonzero(~(forced|absent));q=h-int(forced.sum());free=A[:,J];ordr=np.partition(free,[q-1,q],axis=1);rhs=A[:,-1]-A[:,:-1][:,forced].sum(1);slack=rhs-ordr[:,:q].sum(1)
            if (slack<0).any():return True
            take=(ordr[:,q,None]-free>slack[:,None]).any(0);ban=(free-ordr[:,q-1,None]>slack[:,None]).any(0)
            if take.any() or ban.any():
                forced=forced.copy();absent=absent.copy();forced[J[take]]=1;absent[J[ban]]=1;self.forces+=1
                if step<17:continue
                if (forced&absent).any() or n-absent.sum()<h or forced.sum()>h:return True
                if (forced.sum()==h or n-absent.sum()==h):return self.candidate(forced.astype(float),forced,absent,l,r)!=-1
                J=np.flatnonzero(~(forced|absent));q=h-int(forced.sum());free=A[:,J];rhs=A[:,-1]-A[:,:-1][:,forced].sum(1)
            # Remove rows safe for every fractional solution. The remaining LP only suggests weights.
            rank=np.partition(free,-q,axis=1);active=rank[:,-q:].sum(1)>rhs;mat=A[active];x=forced.astype(float)
            if not len(mat):x[J]=q/len(J)
            else:
                C=free[active];bnd=rhs[active];shift=np.median(C,axis=1).astype(np.int64);C=C-shift[:,None];bnd=bnd-shift*q
                M=np.c_[C/MAX,-np.ones(len(C))];obj=np.r_[np.zeros(len(J)),1.];eq=np.r_[np.ones(len(J)),0][None,:]
                ans=linprog(obj,A_ub=M,b_ub=bnd/MAX,A_eq=eq,b_eq=[q],bounds=[(0.,1.)]*len(J)+[(None,None)],method='highs');self.calls+=1
                if not ans.success:return None
                x[J]=np.clip(ans.x[:-1],0,1);lam=np.round(np.maximum(0.,-ans.ineqlin.marginals)*10**8).astype(np.int64);assert lam.sum()<=101000000
                ok,Y,N=score(mat,h,forced,absent,lam)
                if self.v and (self.calls<=3 or self.calls%200==0):print('bound',self.calls,l,r,depth,len(J),len(C),round(ans.fun,7),round(time.perf_counter()-self.t0,2))
                if ok:return True
                if (Y!=forced).any() or (N!=absent).any():
                    forced=Y;absent=N;self.forces+=1
                    if step<17:continue
                    if (forced&absent).any() or n-absent.sum()<h or forced.sum()>h:return True
            add=self.candidate(x,forced,absent,l,r)
            if add<0:return False
            if not add:break
        if r-l>1:
            self.splits+=1;mid=(l+r)//2
            for a,b in [(l,mid),(mid,r)]:
                result=self.solve(a,b,forced.copy(),absent.copy(),depth+1)
                if result is not True:return result
            return True
        J=np.flatnonzero(~(forced|absent));assert len(J) and x is not None;self.branches+=1
        idx=J[np.argmin(np.abs(x[J]-.5))]
        for value in (x[idx]>=.5,x[idx]<.5):
            u=forced.copy();v=absent.copy();(u if value else v)[idx]=1;result=self.solve(l,r,u,v,depth+1)
            if result is not True:return result
        return True
    def start(self):
        B=self.base;I=self.free;n=self.n;h=self.h
        if B.n-h<B.b or n<h:return True
        if h==0 or n==h:
            W=np.ones(B.n,bool);W[I[:h]]=False;ok,_=B.evaluate(W,0,len(B.P));self.W=B.witness;return not ok
        if not self.root():return True
        return self.solve(0,len(B.P),np.zeros(n,bool),np.zeros(n,bool))
    def stats(self):return dict(nodes=self.nodes,lp=self.calls,groups=self.splits,branches=self.branches,forces=self.forces,seconds=time.perf_counter()-self.t0)

def test():
    rng=np.random.default_rng(6180623);cases=decisions=cuts=lp=0
    for n in range(4,12):
        sets=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);size=sets.sum(1)
        for i in range(34):
            b=int(rng.integers(2,n));k=b-1;R=rng.integers(0,20,(4,n));A=R+rng.integers(0,14,(4,n));v=largest(np.where(sets[:,None,:],R,A),k);tr=largest(R,k);B=tr+((largest(A,k)-tr)*rng.uniform(.15,.85,4)).astype(int)
            M=(A-np.maximum(R,np.partition(R,-k,axis=1)[:,-k,None])>(B-tr)[:,None]).any(0);P=rng.integers(0,35,(3,n));T=largest(P,b)-rng.integers(0,22,3);elig=largest(sets[:,None,:]*P,b)>=T;valid=(v<=B).all(1)&(size>=b)&elig.any(1);opt=int(size[valid].min())
            for m in range(max(b,opt-2),opt+1):
                solver=Fixed((A,R,B,M),P,T,b,n-m,time.perf_counter()+15);out=solver.start();assert out==(m<opt),(n,i,m,opt,out);lp+=solver.calls;decisions+=1
                if not out:
                    W,S,p=solver.W;assert W.sum()==m and W[S].all() and S.sum()==b and (P[p]@S>=T[p]) and (largest(np.where(W,R,A),k)<=B).all()
            X=rng.integers(0,80,(5,n));offset=rng.integers(0,8*n,5);h=int(rng.integers(1,n));d=largest(-X,h)*-1+offset;C=project(X,d,h);good=sets[(size==h)&(sets@X.T<=d).any(1)];assert (good@C[:,:-1].T<=C[:,-1]).all();cuts+=len(good);cases+=1
    z=dict(status='PASS',instances=cases,decisions=decisions,lp=lp,permitted_sets=cuts);store('private_price_tests',z);print(z)

def run(j,total,limit):
    r,C,P,T,b=setup('pilot',j);out=PK/'pilot_pack_internal';res=[];start=time.perf_counter();deadline=start+limit;lower=int(r['final_lb'])+b
    if os.getenv('RESEARCH_DEADLINE'):assert time.time()+limit<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()
    while total>=lower-1:
        model=Fixed(C,P,T,b,int(r['n'])-total,deadline,True);ok=model.start();rec=dict(task=j,total=total,excluded=ok,**model.stats());res.append(rec);print(rec);store(f'private_price_{j}',res)
        if ok is not False:break
        assert total>=lower;W,S,p=model.W;np.savez_compressed(out/f'{j}_{total}.npz',W=W,S=S,p=p);total-=1
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='test':test()
    else:run(*map(int,sys.argv[1:]))


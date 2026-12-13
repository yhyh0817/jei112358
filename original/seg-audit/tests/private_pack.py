"""Post-hoc, solver-independent integer exclusion of less disclosure. Complete counts needed.
Uses a continuous LP solely as a multiplier proposal. No call to the original optimizers.
"""
import datetime,time,bisect,os,sys,json,math,itertools,hashlib
import numpy as np
from scipy.optimize import linprog
from private_more import DROOT,PK,tab,store,from_counts,largest,challenges,primaries
MAX=1000000;RHS=MAX-1;UNIT=1000000

def normalize(row,cap):
    # Exact coefficient relaxation. cap is nonnegative, each entry <= 4*10^12.
    r=np.asarray(row,dtype=np.int64);c=np.asarray(cap,dtype=np.int64)
    assert (c>=0).all() and r.min()>=0 and r.max()<(2**63-1)//MAX
    return np.minimum(MAX,(r*MAX)//(c+1))

def marginal(a,r,k,perm):
    # Hiding i increases a top-k sum by (a_i - max(r_i,kth among other entries))_+.
    arr=sorted(r.tolist());d=np.zeros(len(a),np.int64);idx=len(r)-1-k
    for i in perm:
        y=int(r[i]);x=int(a[i])
        if y==x:continue
        del arr[bisect.bisect_left(arr,y)];d[i]=max(0,x-max(y,arr[idx] if idx>=0 else 0));bisect.insort(arr,x)
    return d

def dual_check(C,x,one,zero,h):
    # Sum lambda times all packing rows. Optimize the remaining scalar terms over the unit box,
    # imposing the assumed branch. Strict integer comparison, no LP status is used to close a node.
    lam=np.maximum(0.,-np.asarray(x));assert np.isfinite(lam).all()
    den=MAX*UNIT;ls=[int(round(v*UNIT))for v in lam];idx=[i for i,v in enumerate(ls)if v]
    if sum(ls)*MAX<2**62:
        z=np.array(ls,np.int64)@C;rem=(den-z).tolist()
    else:rem=[den-sum(ls[i]*int(C[i,j]) for i in idx) for j in range(C.shape[1])]
    raw=RHS*sum(ls)+sum(c if f else (0 if t else max(0,c))for c,f,t in zip(rem,one,zero));return raw<h*den,raw/den,rem,raw,den

class Packed:
    def __init__(self,C,P,T,b,deadline,verbose=False):
        A,R,B,M=C;self.P=P;self.T=T;self.b=b;self.k=b-1;self.n=len(M);self.M=M;self.deadline=deadline;self.verbose=verbose
        self.rank=-np.sort(-P,axis=1);self.slack=largest(P,b)-T;assert (self.slack>=0).all();self.fixed=P-self.rank[:,b,None]>self.slack[:,None];self.F=self.fixed.all(0)|M
        hidden=np.where(self.F,R,A);valid=largest(hidden,self.k)>B
        self.A=hidden[valid];self.R=R[valid];self.B=B[valid];self.gap=self.B-largest(self.R,self.k);assert (self.gap>=0).all();self.cuts={};self.groups={};self.witness=None
        self.nodes=self.calls=self.splitp=self.splity=self.candidates=0;self.lower=[];self.minlb=self.n
    def add(self,j,order):
        d=marginal(self.A[j],self.R[j],self.k,order);w=normalize(d,self.gap[j]);key=w.tobytes()
        if key in self.cuts:return False
        self.cuts[key]=w;return True
    def principal(self,start,end):
        key=(start,end)
        if key not in self.groups:
            r=self.P[start:end];target=self.T[start:end];rank=self.rank[start:end];rows=[]
            offsets=list(range(0,min(self.n-self.b+1,10)))+[10,12,15,20,25,30,40,50,65,80,100,130,160,200,250,300]
            if end-start==1:offsets=list(range(self.n-self.b+1))
            for v in offsets:
                if self.b+v>self.n:continue
                t=rank[:,self.b+v-1];a=np.maximum(0,r-t[:,None]);sl=a.sum(1)+t*self.b-target
                rows.append(normalize(a,sl[:,None]).min(0))
            # Include zero threshold explicitly, even when the smallest coefficient is positive.
            rows.append(normalize(r,(r.sum(1)-target)[:,None]).min(0))
            self.groups[key]=np.unique(np.stack(rows),axis=0)
        return self.groups[key]
    def evaluate(self,W,start,end):
        low=largest(np.where(W,self.R,self.A),self.k)-self.B
        if low.max(initial=0)>0:return False,low
        primary=largest(self.P[start:end]*W,self.b)-self.T[start:end]
        if primary.max()>=0:
            p=start+int(primary.argmax());idx=np.flatnonzero(W);S=np.zeros(self.n,bool);S[idx[np.argsort(-self.P[p,idx])[:self.b]]]=1
            self.witness=(W.copy(),S,p);return True,low
        return False,low
    def separate(self,x,h,start,end,one,zero):
        order=np.argsort(-x,kind='stable');W=np.ones(self.n,bool);W[order[:h]]=False
        if (W[one]).any() or (~W[zero]).any():return 0
        ok,diff=self.evaluate(W,start,end);self.candidates+=1
        if ok:return -1
        if not len(diff):return 0
        # The leading integral prefix and the fractional convex relaxation are separation heuristics only.
        prob=self.R+x*(self.A-self.R);float_gap=largest(prob,self.k)-self.B
        leaders=np.unique(np.r_[np.argsort(-diff)[:5],np.argsort(-float_gap)[:5],np.argsort(-diff/(self.gap+1))[:4]])
        cnt=0
        for j in leaders:
            if diff[j]<=0 and float_gap[j]<=0:continue
            cnt+=self.add(j,order)
        return cnt
    def exclude(self,h,start,end,one=None,zero=None,depth=0):
        if time.perf_counter()>=self.deadline:return None
        self.nodes+=1;n=self.n
        if one is None:one=np.zeros(n,bool);zero=self.F.copy()
        zero=zero|self.fixed[start:end].all(0)
        if (zero&one).any() or n-zero.sum()<h or one.sum()>h:return True
        pri=self.principal(start,end);near=None;cuts=0
        for step in range(36):
            if time.perf_counter()>=self.deadline:return None
            C=np.vstack((pri,*self.cuts.values())) if len(self.cuts) else pri
            # Packing coefficient implications are integral. Fix all items that no longer fit.
            rem=RHS-C[:,one].sum(1)
            if (rem<0).any():return True
            zero|=(C>rem[:,None]).any(0)&~one
            if n-zero.sum()<h:return True
            bound=np.column_stack((one,~zero)).astype(float);sol=linprog(-np.ones(n),A_ub=C/MAX,b_ub=np.full(len(C),RHS/MAX),bounds=bound,method='highs');self.calls+=1
            if not sol.success:return None
            ok,u,rc,exact,den=dual_check(C,sol.ineqlin.marginals,one,zero,h);self.lower.append(u)
            if self.verbose and (self.calls<4 or self.calls%100==0):print('dual',self.calls,self.nodes,h,start,end,depth,'upper',round(u,6),'ineq',len(C),'free',sum(~(one|zero)))
            if ok:return True
            x=np.clip(sol.x,0,1);x[one]=1;x[zero]=0
            # Forcing a single free variable contrary to its best sign costs abs(reduced cost).
            rest=exact-h*den;req=np.array([v>rest for v in rc])&~(one|zero);ban=np.array([v< -rest for v in rc])&~(one|zero)
            add=self.separate(x,h,start,end,one,zero)
            if add<0:return False
            if req.any() or ban.any():
                one=one|req;zero=zero|ban
                if one.sum()>h or n-zero.sum()<h:return True
            if not add and not req.any() and not ban.any():break
            cuts+=max(0,add)
        if end-start>1:
            self.splitp+=1;mid=(start+end)//2
            for l,r in [(start,mid),(mid,end)]:
                ok=self.exclude(h,l,r,one.copy(),zero.copy(),depth+1)
                if ok is not True:return ok
            return True
        free=np.flatnonzero(~(one|zero))
        if not len(free):
            ok,_=self.evaluate(~one,start,end);return not ok
        self.splity+=1;idx=free[np.argmin(np.abs(x[free]-.5))]
        for v in (x[idx]>.5,x[idx]<=.5):
            a,b=one.copy(),zero.copy();(a if v else b)[idx]=True
            ok=self.exclude(h,start,end,a,b,depth+1)
            if ok is not True:return ok
        return True
    def run(self,total):
        self.witness=None
        if total<self.b:return True
        return self.exclude(self.n-total,0,len(self.P))
    def report(self):return dict(nodes=self.nodes,lp=self.calls,price_splits=self.splitp,row_splits=self.splity,attack_cuts=len(self.cuts),candidates=self.candidates)

def check():
    rng=np.random.default_rng(545123);rounds=cuts=exclusions=feasible=prefix=0
    for n in range(4,12):
        subsets=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);count=subsets.sum(1)
        for i in range(28):
            b=int(rng.integers(2,n));k=b-1;R=rng.integers(0,20,(6,n));A=R+rng.integers(0,16,(6,n));v=largest(np.where(subsets[:,None,:],R,A),k);tr=largest(R,k);B=tr+((largest(A,k)-tr)*rng.random(6)).astype(int)
            M=(A-np.maximum(R,np.partition(R,-k,axis=1)[:,-k,None])>(B-tr)[:,None]).any(0)
            P=rng.integers(0,35,(5,n));T=largest(P,b)-rng.integers(0,15,5);elig=largest(P*subsets[:,None,:],b)>=T;valid=(v<=B).all(1)&(count>=b)&elig.any(1);opt=count[valid].min();model=Packed((A,R,B,M),P,T,b,time.perf_counter()+10)
            for j in range(6):
                order=rng.permutation(n);row=marginal(A[j],R[j],k,order);assert ((~subsets)@row<=v[:,j]-tr[j]).all();cuts+=len(subsets)
            for start,end in [(0,5),(2,4),(3,4)]:
                mat=model.principal(start,end);Y=~subsets[elig[:,start:end].any(1)&(count>=b)];assert (Y@mat.T<=RHS).all();prefix+=len(Y)
            for m in range(max(b,opt-2),opt+1):
                ok=model.run(m);assert ok==(m<opt),(n,i,m,opt,ok,model.report());rounds+=1;exclusions+=int(ok);feasible+=1-int(ok)
                if ok is False:
                    W,S,p=model.witness;assert W.sum()==m and W[S].all() and S.sum()==b and (P[p]@S>=T[p]) and (largest(np.where(W,R,A),k)<=B).all()
    out=dict(status='PASS',instances=224,attacker_checks=cuts,primary_checks=prefix,decisions=rounds,excluded=exclusions,feasible=feasible);print(out);store('private_pack_test',out)

def setup(family,j):
    r=next(r for r in tab('public_final_'+family) if int(r['task'])==j)
    with np.load(PK/(family+'_final')/f'{j}.npz')as z:s=z['s'];b=int(z['S'].sum())
    with np.load('cache/public_hist_'+family+'.npz')as hist:upper,lower=from_counts(hist[r['idx']],['none','area','area_overlap'].index(r['tier']),int(round(1000*float(r['margin']))))
    return r,challenges(upper,s,b-1),*primaries(lower,s,b),b

def run(family,limit,jobs=None,trace=False):
    old=json.loads((DROOT/('independent_joint_'+family+'.json')).read_text());todo=jobs or [x['task']for x in old['records']if not x['ok']];results=[];out=PK/(family+'_pack_internal');out.mkdir(exist_ok=True);path='independent_pack_'+family+('_specific' if jobs else '')
    for j in todo:
        if os.getenv('RESEARCH_DEADLINE'):assert time.time()+limit<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()
        start=time.perf_counter();r,C,P,T,b=setup(family,j);model=Packed(C,P,T,b,start+limit,trace);hi=int(r['final_total']);lo=b+int(r['final_lb']);assert lo<=hi
        test=hi-1;ans=model.run(test);steps=[dict(total=test,excluded=ans)]
        while ans is False:
            W,S,p=model.witness;print('integer relaxed witness requires a separate strict check',j,test,p)
            np.savez_compressed(out/f'{j}_{test}.npz',W=W,S=S,p=p);hi=test
            if test<=lo:break
            test-=1;ans=model.run(test);steps.append(dict(total=test,excluded=ans))
        if ans is True:lo=test+1
        rec=dict(task=j,primary=b,proved=ans is True,lower=lo,candidate=hi,steps=steps,seconds=time.perf_counter()-start,**model.report());print(family,rec);results.append(rec);store(path,results)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='test':check()
    else:run(sys.argv[1],float(sys.argv[2]),list(map(int,sys.argv[3:])),len(sys.argv)>3)


"""Four-reader exact branch and bound. Direct held-out verification and proof-tree output."""
import ctypes as ct,itertools,os,sys,time,math,json
from pathlib import Path
import numpy as np
from certificate import assignment,dual_bound
from common import save,read,dump
lib=ct.CDLL(str(Path('cache/box1024.dll' if os.name=='nt' else 'cache/box.so').resolve()))
I=ct.c_int;D=ct.c_double;P=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');PI=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');PB=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
lib.dp_test.restype=D;lib.dp_test.argtypes=[I,P,I,D];lib.box_solve.restype=I;lib.box_solve.argtypes=[I,P,PI,P,P,D,I,I,P,P,PB,I,P,PI]
POP=np.array([s.bit_count() for s in range(8)])

def build(g,u,nom,T):
    n=len(g);assert g.shape==(n,4) and 3<=n<=1024;ii=np.arange(n);nom=np.asarray(nom,np.int32);q=np.bincount(nom,minlength=4);assert (q>0).all();assert np.isfinite(g).all() and np.all(u>=g-1e-10)
    G,A=assignment(g,q,True);_,_,p=dual_bound(g,A,True);p=p[0]-p;slack=T-G
    assert slack>0 and abs(np.max(g-p,axis=1).sum()+p@q-G)<1e-8
    B=np.zeros((4,4));space=np.arange(4)[None]!=nom[:,None];choices=np.where(space)[1].reshape(n,3)
    for x,y in itertools.permutations(range(4),2):
        j=np.flatnonzero(A==x);s=np.sort(g[j,y]-g[j,x])[::-1].cumsum();B[x,y]=np.min((slack-s+2.e-9)/np.arange(1,len(j)+1))
    for j in range(4):B=np.minimum(B,B[:,j,None]+B[None,j,:])
    lo=-B[0].copy();hi=B[:,0].copy();assert (lo<=p+1e-10).all() and (p<=hi+1e-10).all()
    S=np.zeros((n,8,4),bool)
    for b in range(3):S[ii[:,None],np.arange(8)[None],choices[:,b,None]]=((np.arange(8)>>b)&1).astype(bool)[None]
    v=np.where(S,g[:,None,:],u[:,None,:]);return v,nom,lo,hi,p,S,G

def recover(v,nom,p,S,B):
    n=len(v);ii=np.arange(n);cost=(v-p).max(-1)+p[nom,None];dp=np.full(B+1,np.inf);dp[0]=0.;trace=[]
    for row in cost:
        step=np.full((8,B+1),np.inf)
        for j,k in enumerate(POP):
            if k<=B:step[j,k:]=dp[:B+1-k]+row[j]
        dp=np.min(step,axis=0);trace.append(np.argmin(step,0))
    left=B;chosen=np.zeros(n,int)
    for i in reversed(range(n)):
        chosen[i]=trace[i][left];left-=POP[chosen[i]]
    assert left==0;mask=S[ii,chosen];assert mask.sum()==B and not mask[ii,nom].any();return dp[B],mask

def solve(g,u,nom,T,ub=None,limit=20000,record=False):
    start=time.perf_counter();v,nom,lo,hi,price,S,G=build(g,u,nom,T);n=len(nom);stats=np.empty(8);log=np.empty(limit if record else 1,dtype=np.uint8)
    upper=3*n if ub is None else int(ub);initial=upper
    if not record:
        # At one fully-informed dual point, exact cardinality-DP binary search for a useful initial incumbent.
        l=-1;h=upper
        while l+1<h:
            k=(l+h)//2;test,_=recover(v,nom,price,S,k)
            if test<T-1e-10:h=k
            else:l=k
        upper=h
    price_valid=(upper<initial) or initial==3*n
    if upper:
        knot_list=[np.unique(v[:,:,j]-v[:,:,k]) for j,k in itertools.combinations(range(4),2)];knots=np.concatenate(knot_list);ptr=np.cumsum([0]+list(map(len,knot_list)),dtype=np.int32)
        upper=lib.box_solve(n,v,nom,lo,hi,T,upper-1,limit,price,stats,log,int(record),knots,ptr);assert upper>=0
        price_valid=(price_valid or stats[5]>0) and not record
    else:stats[:]=0
    extra=dict(price=price.copy(),lo=lo,hi=hi)
    if not record and price_valid:
        value,mask=recover(v,nom,price,S,upper);true=np.where(mask,g,u);worst,y=assignment(true,np.bincount(nom,minlength=4),True);dual_bound(true,y,True)
        assert worst<=value+1e-8 and value<=T+1e-8 and mask.sum()==upper and np.all(1-mask[np.arange(n),nom]);extra.update(mask=mask,worst=y,bound=value,loss=worst)
    if record:extra['tree']=log[:int(stats[0])].copy()
    desc=dict(upper=upper,closed=int(stats[6]==0),nodes=int(stats[0]),cuts=int(stats[1]),price_tests=int(stats[2]),depth=int(stats[3]),prune_slack=stats[4],improvements=int(stats[5]),graphcuts=int(stats[7]),elapsed=time.perf_counter()-start)
    return desc,extra

def batch(limit,start=0,end=90,sub='trial',proof=False):
    from multi_riga import panels
    t0=time.perf_counter();out=[];path=Path('results/witnesses/box');path.mkdir(exist_ok=True,parents=True)
    for j,(keys,g,u,sf,nom,T) in enumerate(panels()):
        if j<start or j>=end:continue
        margin=.01 if keys['target']=='disc' else .03;T+=len(nom)*margin
        if assignment(g,np.bincount(nom,minlength=4),True)[0]>=T:continue
        for name,optimism in [('none',u),('area_overlap',sf)]:
            desc,w=solve(g,optimism,nom,T,limit=limit);closed=desc['closed'];row=dict(**keys,case=j,tier=name,threshold=T,**desc);print(j,name,desc['upper'],closed,desc['nodes'],round(desc['elapsed'],3),round(time.perf_counter()-t0,1))
            if proof and closed:
                info,proofdata=solve(g,optimism,nom,T,ub=desc['upper'],limit=limit,record=True);assert info['closed'] and info['upper']==desc['upper'];row['proof_nodes']=info['nodes'];row['proof_seconds']=info['elapsed'];w['tree']=proofdata['tree']
            out.append(row);np.savez_compressed(path/f'{sub}_{j}_{name}.npz',**w);save('box_'+sub,out)
    print('closed',sum(z['closed'] for z in out),'/',len(out),round(time.perf_counter()-t0,2))
if __name__=='__main__':batch(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],'--proof' in sys.argv)

"""Four-reader audit, using V1 caller, original proof format and independent checker."""
import os,ctypes as ct,time,itertools,datetime,hashlib,json,contextlib,sys
from pathlib import Path
import numpy as np
import box
from box import P,I,D,PI,PB
from certificate import assignment,dual_bound
from paired_clock import via_box,direct_check,digest,tasks,via_scip
from verify_boxes import check
V=Path(os.environ['V2']);R=Path(os.environ['V1']);NOW=time.perf_counter
assert Path.cwd()==R and all(os.getenv(s)=='1' for s in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'))
lib=ct.CDLL(str(V/'cache/audit2.dll'));lib.frontier.argtypes=[I,P,PI,P,D,I,PB,P];lib.frontier.restype=I
lib.audit2.argtypes=lib.box_solve.argtypes=box.lib.box_solve.argtypes;lib.audit2.restype=lib.box_solve.restype=I
lib.v2_unit.argtypes=[I,P,PI,P,P,I,D,P,P];lib.v2_unit.restype=I
METHODS=('V1','R','E','C','A')
def deadline():
    assert time.time()<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()
@contextlib.contextmanager
def stayawake():
    k=ct.windll.kernel32.SetThreadExecutionState if os.name=='nt' else None
    if k:k.argtypes=[ct.c_uint32];k.restype=ct.c_uint32;previous=k(0x80000001);assert previous
    try:yield
    finally:
        if k:k(0x80000000)
def stamp():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def pj(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf8')
def frontier(v,o,p,T,maxb):
    path=np.empty(len(o),np.uint8);value=np.zeros(1);b=lib.frontier(len(o),v,o,p,T,maxb,path,value);assert 0<=b<=maxb,(b,T,maxb)
    return b,path,float(value[0])
def solve(method,g,u,o,H,limit):
    if method=='V1':return via_box(g,u,o,H,limit)
    assert method in METHODS
    start=NOW();v,o,l,h,price,S,G=box.build(g,u,o,H);n=len(o);assert np.all(g<=u+1e-12) and np.all(v[:,7,:]==g)
    ii=np.arange(n);b0,path,bound=frontier(v,o,price,H,3*n);b=b0;st=np.zeros(14);trace=np.empty(limit,np.uint8);tree=np.empty(0,np.uint8)
    rebuilt=0.;phase=NOW();init=phase-start;closed=True
    if b:
        kl=[np.unique(v[:,:,j]-v[:,:,k]) for j,k in itertools.combinations(range(4),2)]
        knots=np.concatenate(kl);ptr=np.cumsum([0]+list(map(len,kl)),dtype=np.int32)
        if method=='R':
            b=lib.box_solve(n,v,o,l,h,H,b-1,limit,price,st,trace,0,knots,ptr);closed=st[6]==0
            if closed and b>0:
                a=NOW();q=np.zeros(8);z=lib.box_solve(n,v,o,l,h,H,b-1,limit,price,q,trace,1,knots,ptr);assert z==b
                closed=q[6]==0;tree=trace[:int(q[0])].copy();rebuilt=NOW()-a
        else:
            b=lib.audit2(n,v,o,l,h,H,b-1,limit,price,st,trace,('E','C','A').index(method),knots,ptr);closed=st[6]==0
            tree=trace[:int(st[8])].copy()
        assert 0<=b<=b0
        if b<b0:
            rb,path,bound=frontier(v,o,price,H,b);assert rb==b,(rb,b)
    mask=S[ii,path];assert mask.sum()==b and not np.any(mask[ii,o]);x=np.where(mask,g,u);worst,y=assignment(x,np.bincount(o,minlength=4),True);dual_bound(x,y,True)
    assert worst<=bound+1e-8 and bound<H and not (mask & (g==-8)).any()
    info=dict(price=price,lo=l,hi=h,mask=mask,worst=y,bound=bound,loss=worst)
    if closed:info['tree']=tree
    wall=NOW()-start
    return dict(seconds=wall,solve_seconds=wall-rebuilt,tree_seconds=rebuilt,nodes=int(st[0]),tree_nodes=len(tree),cost=int(b),closed=int(closed),initial=b0,init_seconds=init,checks=int(st[2]),depth=int(st[3]),graph=int(st[7]),prechecks=int(st[9]),touched=int(st[10]),stable=int(st[11]),precut=int(st[12]),projects=int(st[13])),info

def verify(g,u,o,H,z,w):
    assert w['mask'].sum()==z['cost'];margin=direct_check(g,u,o,H,w['mask']);ts=NOW();extra={}
    if z['closed']:
        v=check(dict(case=-1,tier='v2',upper=z['cost']),g,u,o,H,w)
        extra=dict(corners=int(v['corners']),slack=v['slack'],feasible_slack=v['feasible_slack'],full_dp=int(v['full_dp']))
    replay=NOW()-ts;return dict(margin=margin,replay=replay,total=z['seconds']+replay,**extra)
def checked(method,item):
    deadline();m,g,u,o,H,limit=item;z,w=solve(method,g,u,o,H,limit);z.update(verify(g,u,o,H,z,w));return z,w

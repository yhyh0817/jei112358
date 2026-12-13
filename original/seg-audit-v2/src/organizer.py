"""Organizer only. Never call the outside substitution algorithms in this process."""
import sys,csv,ctypes as ct,numpy as np,json,time,os,hashlib,datetime
from fractions import Fraction as F
from pathlib import Path
from private_more import from_counts,challenges,primaries,joint_exclude,largest
from private_price import Fixed
from public_geometry import verify,floor,D,possible,eye
V=Path(os.environ['V2']);OUT=V/'results';root=Path(os.environ['V1']);bank_path=root/'cache/public_hist_transfer.npz';ts=time.perf_counter

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def init(j,bank):
    eye.cache_clear();f=root/f'results/witnesses/public_two/transfer_counts/{j}.npz';z=verify(f)
    with np.load(f) as fp:p=dict(fp)
    raw=bank[str(j//9)];m=z['primary']+z['extra'];W=p['backup'][:,0,0]>=0;s=p['s'].astype(np.int64);n=len(s);b=z['primary'];t=int(p['level']);margin=int(p['margin_milli'])
    assert np.array_equal(raw.sum(2),p['base']) and np.array_equal(raw[W,:,1],p['backup'][W]) and m==int(W.sum())
    if t>=1:assert np.array_equal(p['area'],raw[:,:,1].sum(2))
    if t==2:assert np.array_equal(p['overlap'],raw[:,:,1,4:].sum(2))
    assert t==j%9//3 and margin==(0,1,20)[j%3]
    up,down=from_counts(raw,t,margin);p['backup']=raw[:,:,1].copy();assert not possible(down[0][1],down[0][2],s,down[1],b-1)
    assert possible(up[0][1],up[0][2],s,up[1],b)
    if b==m:return p,W,s,b,up,down,None,None,None,b
    assert 1<b<n;C=challenges(up,s,b-1);P,T=primaries(down,s,b);M=C[-1];u=int(M.sum())
    def agg(x):return np.column_stack((np.zeros(len(x),np.int64),np.sort(x,axis=1)[:,::-1].cumsum(1)))
    x=agg(P[:,M]);y=agg(P[:,~M]);lb=b
    for r in range(min(b,u),max(-1,b-n+u-1),-1):
        if np.any(x[:,r]+y[:,b-r]>=T):lb=b+u-r;break
    else:raise ValueError('inconsistent full primary')
    assert b<=lb<=m;return p,W,s,b,up,down,C,P,T,lb

def publish(p,W,s,b,up,down,path):
    (l,g,u),H=up;(lo,go,uo),ho=down;v=np.where(W,g,u);price=np.unique(np.r_[v*s,u*s]);x=price[:,None]*s;cost=np.maximum(0,u-x);savings=cost-np.maximum(0,v-x);worst=cost.sum(1)-largest(savings,b);k=int(worst.argmin())
    if worst[k]>H or possible(np.where(W,go,lo),uo,s,ho,b-1):return False
    pick=np.flatnonzero(W);S=np.zeros(len(W),bool);S[pick[np.argsort(-savings[k,pick],kind='stable')[:b]]]=True;at=int(price[k]);p0=at/D
    if floor(F(p0))<at:p0=np.nextafter(p0,np.inf)
    assert floor(F(float(p0)))==at;z=dict(p);z['price']=np.array(p0);z['S']=S;z['backup']=z['backup'].copy();z['backup'][~W]=-1
    if path is not None:
        path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**z);stats=verify(path);assert stats['primary']==b and stats['extra']==W.sum()-b
    return True

def solve(j,bank,mode,limit):
    start=ts();p,W,s,b,up,down,C,P,T,bound=init(j,bank);n=len(s);m=int(W.sum());l=bound;h=m;hist=[];issue='';end=start+limit
    while l<h:
        target=(l+h-1)//2;model=Fixed(C,P,T,b,n-target,end);answer=model.start();hist.append(dict(m=target,excluded=answer,**model.stats()))
        if answer is None:issue='time_or_lp';break
        if answer:l=target+1;continue
        candidate=model.W[0];assert candidate.sum()==target
        if not publish(p,candidate,s,b,up,down,None):issue='rounding';break
        W=candidate;h=target
    file=V/'packets'/mode/'transfer'/f'{j}.npz';assert publish(p,W,s,b,up,down,file);assert W.sum()==h
    return dict(task=j,n=n,b=b,initial=m,overlap_lower=bound,lb=l,ub=h,closed=int(l==h),steps=hist,issue=issue,seconds=ts()-start,packet=str(file.relative_to(V)),sha256=sha(file))

def recheck(j,bank,a):
    start=ts();p,W,s,b,up,down,C,P,T,bound=init(j,bank);f=V/a['packet'];assert sha(f)==a['sha256'];z=verify(f);m=a['ub'];checked=a['lb'];assert z['primary']==b and m==b+z['extra']
    with np.load(f,allow_pickle=False) as fp:
        for k in ('s','area','overlap','base','level','margin_milli'):assert np.array_equal(fp[k],p[k])
        published=fp['backup'][:,0,0]>=0;assert np.array_equal(fp['backup'][published],p['backup'][published]);assert publish(p,published,s,b,up,down,None)
    if checked==b:kind='size';excluded=True
    else:
        excluded,info=joint_exclude(C,P,T,b,s,checked-1,seconds=2);kind='propagation'
        if excluded is not True and excluded!=True:
            kind='integer_dual_replay';model=Fixed(C,P,T,b,len(s)-checked+1,ts()+120);excluded=model.start()
    assert excluded,(j,checked,kind,excluded);return dict(task=j,checked=checked,upper=m,rule=kind,pass_lower=True,seconds=ts()-start)

def main(pilot,repeat,limit):
    assert sha(V/'protocol/joint_transfer.md')==(V/'protocol/joint_transfer.sha256').read_text(encoding='utf-8-sig').split()[-1].lower()
    mode='organizer_pilot' if pilot else 'organizer';tag=mode+('_review' if repeat else '')
    if not pilot:assert (OUT/'joint_public_pilot_done.json').exists()
    cases=sorted(int(f.stem) for f in (root/'results/witnesses/public_two/transfer_counts').glob('*.npz'));assert len(cases)==138
    if pilot:cases=cases[:4];assert cases==[2,5,8,11]
    if repeat:batch={z['task']:z for z in [json.loads(q) for q in (OUT/(mode+'.jsonl')).read_text().splitlines()]};assert len(batch)==len(cases)
    keys=[Path(__file__),bank_path,root/'tests/private_price.py',root/'tests/private_more.py',root/'tests/private_pack.py',root/'tests/public_geometry.py'];digest={str(f):sha(f) for f in keys};q0=V/'protocol/organizer_start.json'
    if q0.exists():assert json.loads(q0.read_text())['sha256']==digest
    else:q0.write_text(json.dumps(dict(sha256=digest,at=datetime.datetime.now().astimezone().isoformat()),ensure_ascii=False,indent=2))
    started=ts();rows=[];file=OUT/(tag+'.jsonl')
    with np.load(bank_path) as bank,file.open('x',encoding='utf8') as fp:
        for idx,j in enumerate(cases):
            assert time.time()+122<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()
            row=recheck(j,bank,batch[j]) if repeat else solve(j,bank,mode,limit);rows.append(row);fp.write(json.dumps(row,default=lambda v:v.item())+'\n');fp.flush()
            print(idx+1,j,row.get('lb',row.get('checked')),row.get('ub',row.get('upper')),row.get('issue',row.get('rule')),round(row['seconds'],2),'elapsed',round(ts()-started,1))
    z=dict(n=len(rows),seconds=ts()-started,sha256=sha(file),closed=sum(x.get('closed',x.get('pass_lower')) for x in rows),at=datetime.datetime.now().astimezone().isoformat());(OUT/(tag+'_done.json')).write_text(json.dumps(z,indent=2));print(z)
if __name__=='__main__':
    f=ct.windll.kernel32.SetThreadExecutionState;f.argtypes=[ct.c_uint32];f.restype=ct.c_uint32;assert f(0x80000001)
    try:main(sys.argv[1]=='pilot',sys.argv[2]=='review',60.)
    finally:f(0x80000000)

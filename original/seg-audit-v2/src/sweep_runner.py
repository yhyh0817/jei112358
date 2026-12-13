"""Exhaust all one-in/two-out numerical intervals, both directed rounding directions."""
from sweep import *
from external import index,filehash,FIRST,tables
from realize import reconstruct,lift
import sys,datetime,ctypes as ct

def validate():
    assert json.loads((OUT/'sweep_unit.json').read_text())['passed'];fn=V/'protocol/sweep.md';assert filehash(fn)==(V/'protocol/sweep.sha256').read_text(encoding='utf-8-sig').split()[-1].lower()

def timings(path,rng):
    # Both implementations receive their own precomputed rank tables; charge interval computation only.
    v=unpack(path);w=v['visible'];ids=np.flatnonzero(~w);pairs=pairs_for(w,128);T=expand(pairs,ids);a,b=tables(v);c,d=sides(v);times={'scalar':[],'sweep':[]};order=[]
    def orig():return matched_ref(a,T,v['down'],True),matched_ref(b,T,v['up'],False)
    def fast():return c.query(pairs).ravel(),d.query(pairs).ravel()
    for block in (a,b):block.thresholds(T[:1])
    for block in (c,d):block.query(pairs[:1])
    for i in range(3):
        funcs=['scalar','sweep'];rng.shuffle(funcs);order.append(funcs[0]);answers={}
        for k in funcs:
            tic=clock();answers[k]=orig() if k=='scalar' else fast();times[k].append(clock()-tic)
        for r1,r2 in zip(answers['scalar'],answers['sweep']):assert np.array_equal(r1,r2)
    return dict(**times,pairs=len(pairs),triples=len(T),first=order,ratio=float(np.median(times['scalar'])/np.median(times['sweep'])))

def study(v,family,path,mode):
    W=v['visible'];b=v['b'];m=int(W.sum());n=v['n'];primary=v['packet']['S'];assert m>b>=2;tic=clock();P=pairs_for(W);ids=np.flatnonzero(~W);N=len(P)*len(ids)
    result=dict(b=b,m=m,n=n,total=N,pairs=len(P),filehash=filehash(path),witnesses={},lift_fail=0)
    if not len(ids):return dict(**result,strict=0,strict_ends=0,outer=0,outer_ends=0,strict_fixed=0,outer_fixed=0,seconds=clock()-tic)
    for loose in (False,True):
        t0=clock();a,c=sides(v,loose);label='outer' if loose else 'strict';okall=endall=fixedall=checked=0;result[label+'_setup']=clock()-t0
        idx=ids[None,:];jitter=1 if loose else 0
        for ix in range(0,len(P),384):
            pairs=P[ix:ix+384];L=a.query(pairs);U=c.query(pairs);checked+=L.size
            ok=L<=U+jitter
            # Endpoints must be tested using the same underlying rational value in both grids.
            ed=((a.l[idx]>=L)&(c.l[idx]<=U))|((a.u[idx]>=L)&(c.u[idx]<=U));assert not (ed&~ok).any()
            fixed=((a.u[idx]>=L)&(c.u[idx]<=U))&(~primary[pairs].any(1))[:,None]
            okall+=int(ok.sum());endall+=int(ed.sum());fixedall+=int(fixed.sum())
            if loose:continue
            for tag,accept in [('endpoints',ed),('interior',ok&~ed)]:
                if tag in result['witnesses'] or not accept.any():continue
                for p,r in np.argwhere(accept):
                    i=int(ids[r]);j,h=map(int,pairs[p]);low,high=interval_one(v,j,h,i)
                    # Compare clamped integer ranges against the independent one-slot oracle.
                    assert max(low+1,int(a.l[i]))==L[p,r] and min(high,int(c.u[i]))==U[p,r]
                    x=lift(v,i,low,high,'ends' if tag=='endpoints' else 'inside')
                    if x is None:result['lift_fail']+=1;continue
                    sub,g,kind=x;file=V/'packets'/mode/family/tag/path.name;stats=reconstruct(v,(j,h,i),sub,tag,(low,high),file)
                    result['witnesses'][tag]=dict(**stats,kind=kind,file=str(file.relative_to(V)),sha256=filehash(file));break
        assert checked==N;result.update({label:okall,label+'_ends':endall,label+'_fixed':fixedall,label+'_seconds':clock()-t0});del a,c
    assert result['strict']<=result['outer'] and result['strict_ends']<=result['outer_ends'] and result['strict_fixed']<=result['outer_fixed']
    assert bool(result['strict_ends'])==('endpoints' in result['witnesses']);result['seconds']=clock()-tic;return result

def go(pilot):
    validate();start=clock();mode='sweep_pilot' if pilot else 'sweep_all';rng=np.random.default_rng(498106);rows=[]
    files=['src/sweep.py','src/sweep.c','cache/sweep.dll','src/sweep_runner.py','protocol/sweep.md','tests/sweep_unit.py','src/realize.py','src/outside.py']
    freeze=V/'protocol/sweep_start.json';sig={f:filehash(V/f) for f in files}
    if not freeze.exists():freeze.write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),files=sig),indent=2))
    else:assert json.loads(freeze.read_text())['files']==sig
    if not pilot:assert json.loads((OUT/'sweep_pilot_done.json').read_text())['checks_passed']
    with (OUT/(mode+'.jsonl')).open('x',encoding='utf8') as f:
        for family,path in index(pilot):
            assert time.time()<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp();eye.cache_clear();v=unpack(path);j=int(path.stem)
            if v['visible'].sum()==v['b']:continue
            orig=verify(path);assert orig['primary']==v['b'];z=study(v,family,path,mode)
            row=dict(family=family,task=j,original=str(path.relative_to(V.parent/'seg-audit')),pilot=int(j in FIRST[family]),**z)
            if pilot:row['timings']=timings(path,rng)
            f.write(json.dumps(row,ensure_ascii=False,default=lambda a:a.item())+'\n');f.flush();rows.append(row)
            print(len(rows),family,j,'N',z['total'],'hit',z['strict'],'ends',z['strict_ends'],'outer ends',z['outer_ends'],'time',round(z['seconds'],3),'speedup',round(row.get('timings',{}).get('ratio',0),1),'elapsed',round(clock()-start,1))
    assert len(rows)==(8 if pilot else 99)
    complete=dict(checks_passed=True,cases=len(rows),seconds=clock()-start,at=datetime.datetime.now().astimezone().isoformat(),hash=filehash(OUT/(mode+'.jsonl')))
    if pilot:
        ratios=np.array([q['timings']['ratio'] for q in rows]);complete.update(median_speedup=float(np.median(ratios)),wins=int((ratios>1).sum()),speed_gate=bool(np.median(ratios)>=2 and (ratios>1).sum()>=6))
    (OUT/(mode+'_done.json')).write_text(json.dumps(complete,indent=2));print(complete)
if __name__=='__main__':
    kw=ct.windll.kernel32.SetThreadExecutionState;kw.argtypes=[ct.c_uint32];kw.restype=ct.c_uint32;assert kw(0x80000001)
    try:go(sys.argv[1]=='pilot')
    finally:kw(0x80000000)

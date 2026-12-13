from sweep_runner import *
from outside import guard
import csv

def test(pilot):
    validate();assert filehash(V/'protocol/transfer.md')==(V/'protocol/transfer.sha256').read_text(encoding='utf-8-sig').split()[-1].lower()
    for f,v in json.loads((V/'protocol/sweep_start.json').read_text())['files'].items():assert filehash(V/f)==v
    root=V.parent/'seg-audit';source=root/'results/witnesses/public_two/transfer_counts';paths=sorted(source.glob('*.npz'),key=lambda p:int(p.stem));assert len(paths)==138
    if not pilot:assert json.loads((OUT/'transfer_pilot_done.json').read_text())['passed']
    tag='transfer_pilot' if pilot else 'transfer';start=clock();cases=hits=extra=0
    with (OUT/(tag+'.jsonl')).open('x',encoding='utf8') as f:
        for path in paths:
            assert time.time()<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp();eye.cache_clear();orig=verify(path);v=unpack(path);b=v['b'];m=int(v['visible'].sum());j=int(path.stem)
            if m==b and pilot:continue
            lower,M,q=guard(v['down'],v['up'],v['s'],floor(v['cut']),ceil(v['cut']),v['visible'],b);assert b<=lower<=m
            if m>b:
                z=study(v,'transfer',path,tag);extra+=1
                if z['witnesses']:assert lower<m;hits+=1
                for name,x in z['witnesses'].items():
                    file=V/x['file'];y=verify(file);assert y['primary']==b and y['primary']+y['extra']==m-1
                    with np.load(file) as a:
                        for k in ('area','overlap','s','base','level','margin_milli'):assert np.array_equal(a[k],v['packet'][k]);
                        both=(a['backup'][:,0,0]>=0)&v['visible'];assert np.array_equal(a['backup'][both],v['packet']['backup'][both])
            else:z=dict(n=v['n'],m=m,b=b,witnesses={},filehash=filehash(path),total=0,strict=0,strict_ends=0,outer=0,outer_ends=0,strict_fixed=0,outer_fixed=0,seconds=0,lift_fail=0)
            cases+=1;entry=dict(family='transfer',task=j,original=str(path.relative_to(root)),pilot=int(m>b and extra<=4),lower=lower,M=M,q=q,**z);f.write(json.dumps(entry,default=lambda v:v.item())+'\n');f.flush()
            print(cases,j,'nontrivial',extra,'found',hits,'tested',z['total'],'strict',z['strict'],'ends',z['outer_ends'],'elapsed',round(clock()-start,2))
            if pilot and extra==4:break
    assert cases==(4 if pilot else 138);record=dict(passed=True,cases=cases,extra=extra,hits=hits,seconds=clock()-start,sha256=filehash(OUT/(tag+'.jsonl')),at=datetime.datetime.now().astimezone().isoformat());(OUT/(tag+'_done.json')).write_text(json.dumps(record,indent=2));print(record)
if __name__=='__main__':test(sys.argv[1]=='pilot')

"""Reader only. No loading of the organizer's private count archive. Accepts original or extended packets."""
from sweep_runner import *
from outside import guard

def process(folder,tag,review,expected):
    validate();stamp=OUT/(folder+'_done.json');assert stamp.exists() and (OUT/(review+'_done.json')).exists();assert filehash(OUT/(folder+'.jsonl'))==json.loads(stamp.read_text())['sha256']
    for f,v in json.loads((V/'protocol/sweep_start.json').read_text())['files'].items():assert filehash(V/f)==v
    jobs=[json.loads(q) for q in (OUT/(folder+'.jsonl')).read_text().splitlines()];assert len(jobs)==expected
    checks={r['task']:r for r in [json.loads(q) for q in (OUT/(review+'.jsonl')).read_text().splitlines()]};assert len(checks)==len(jobs)
    start=clock();rows=[]
    with (OUT/(tag+'.jsonl')).open('x',encoding='utf8') as fp:
        for job in jobs:
            eye.cache_clear();j=job['task'];path=V/job['packet'];assert filehash(path)==job['sha256'] and checks[j]['pass_lower'];orig=verify(path);v=unpack(path);b=v['b'];m=int(v['visible'].sum());assert m==job['ub']==checks[j]['upper'] and b==job['b']
            lower,M,q=guard(v['down'],v['up'],v['s'],floor(v['cut']),ceil(v['cut']),v['visible'],b);assert b<=lower<=m
            if m>b:
                z=study(v,'transfer',path,tag)
                if z['witnesses']:assert lower<m
                for k,x in z['witnesses'].items():
                    proof=verify(V/x['file']);assert proof['primary']==b and proof['primary']+proof['extra']==m-1
            else:z=dict(n=v['n'],m=m,b=b,witnesses={},filehash=filehash(path),total=0,strict=0,strict_ends=0,outer=0,outer_ends=0,strict_fixed=0,outer_fixed=0,seconds=0,lift_fail=0)
            entry=dict(family='transfer',task=j,original=str(path.resolve()),closed=job['closed'],pilot=int(j in (2,5,8,11)),lower=lower,mandatory=M,overlap=q,**z);fp.write(json.dumps(entry,default=lambda v:v.item())+'\n');fp.flush();rows.append(entry)
            print(len(rows),j,'b',b,'m',m,'tested',z['total'],'strict',z['strict'],'outer ends',z['outer_ends'],'elapsed',round(clock()-start,2))
    assert len(rows)==expected;record=dict(passed=True,cases=len(rows),seconds=clock()-start,sha256=filehash(OUT/(tag+'.jsonl')),at=datetime.datetime.now().astimezone().isoformat());(OUT/(tag+'_done.json')).write_text(json.dumps(record,indent=2));print(record)
if __name__=='__main__':
    if sys.argv[1]=='pilot':process('organizer_pilot','joint_public_pilot','organizer_pilot_review',4)
    elif sys.argv[1]=='main':process('organizer','joint_public','organizer_review',138)
    else:process(sys.argv[1],sys.argv[2],sys.argv[1]+'_review',138)

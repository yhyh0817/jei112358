from sweep_runner import *
from outside import guard
import csv

def matched(pilot):
    validate();assert filehash(V/'protocol/paired_design.md')==(V/'protocol/paired_design.sha256').read_text(encoding='utf-8-sig').split()[-1].lower();root=V.parent/'seg-audit'
    for f,v in json.loads((V/'protocol/sweep_start.json').read_text())['files'].items():assert filehash(V/f)==v
    if not pilot:assert json.loads((OUT/'matched_pilot_done.json').read_text())['passed']
    tag='matched_pilot' if pilot else 'matched';start=clock();rows=[]
    with (OUT/(tag+'.jsonl')).open('x',encoding='utf8') as fp:
        for family,base in index(pilot):
            assert time.time()<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp();eye.cache_clear();j=int(base.stem);path=base.parents[1]/('pilot_split_counts' if family=='pilot' else 'ima_counts')/base.name
            current=verify(path);v=unpack(path);w=v['visible'];m=int(w.sum());b=v['b'];p=v['packet']
            with np.load(base) as a:
                assert a['S'].sum()==b and (a['backup'][:,0,0]>=0).sum()<=m
                for k in ('area','overlap','base','s','level','margin_milli'):assert np.array_equal(a[k],p[k])
                both=(a['backup'][:,0,0]>=0)&w;assert np.array_equal(a['backup'][both],p['backup'][both])
            lower,M,q=guard(v['down'],v['up'],v['s'],floor(v['cut']),ceil(v['cut']),v['visible'],b);assert b<=lower<=m
            if m>b:
                z=study(v,family,path,tag)
                if z['witnesses']:assert lower<m
                for name,x in z['witnesses'].items():
                    res=verify(V/x['file']);assert res['primary']==b and res['primary']+res['extra']==m-1
            else:z=dict(n=v['n'],m=m,b=b,witnesses={},filehash=filehash(path),total=0,strict=0,strict_ends=0,outer=0,outer_ends=0,strict_fixed=0,outer_fixed=0,seconds=0,lift_fail=0)
            entry=dict(family=family,task=j,original=str(path.relative_to(root)),pilot=int(j in FIRST[family]),lower=lower,mandatory=M,overlap=q,**z);fp.write(json.dumps(entry,default=lambda v:v.item())+'\n');fp.flush();rows.append(entry)
            print(len(rows),family,j,'b',b,'m',m,'tested',z['total'],'strict',z['strict'],'ends',z['outer_ends'],'elapsed',round(clock()-start,2))
    assert len(rows)==(8 if pilot else 150);record=dict(passed=True,cases=len(rows),seconds=clock()-start,sha256=filehash(OUT/(tag+'.jsonl')),at=datetime.datetime.now().astimezone().isoformat());(OUT/(tag+'_done.json')).write_text(json.dumps(record,indent=2));print(record)
if __name__=='__main__':matched(sys.argv[1]=='pilot')

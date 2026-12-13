"""Replay in isolated mode. Does not import the code which generated the substitutions."""
from pathlib import Path
from fractions import Fraction
import hashlib,importlib.util,json,os,sys,collections,time
import numpy as np
V=Path(__file__).resolve().parents[1];R=V.parent/'seg-audit'
file=R/'tests/public_geometry.py';s=importlib.util.spec_from_file_location('old_verify',file);old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):
    with np.load(f,allow_pickle=False) as z:return dict(z)
def run(pilot):
    start=time.perf_counter();tag='outside_pilot' if pilot else 'outside';fp=V/'results'/(tag+'.jsonl');rows=[json.loads(x) for x in fp.read_text(encoding='utf8').splitlines()];assert len(rows)==(8 if pilot else 150)
    total=collections.Counter();assert len({(x['family'],x['task']) for x in rows})==len(rows)
    for row in rows:
        source=R/row['original'];assert sha(source)==row['input_sha256'];old.eye.cache_clear();orig=old.verify(source);a=read(source);known=a['backup'][:,0,0]>=0;assert orig['primary']==row['b'] and int(known.sum())==row['m'];total['originals']+=1
        assert row['b']<=row['lower']<=row['m'];assert (row['lower']==row['m'])==(row['status']=='proved');assert (row['status']=='counterexample')==bool(row['witnesses'])
        assert row['adaptive']==max(row['endpoints'],row['interior']) and row['fixed']<=row['endpoints']
        assert set(row['witnesses'])=={k for k in ('fixed','endpoints','interior') if row[k]}
        for k,v in row['witnesses'].items():
            target=V/v['file'];assert sha(target)==v['sha256'];old.eye.cache_clear();brief=old.verify(target);z=read(target);new=z['backup'][:,0,0]>=0
            for fld in ('base','area','overlap','s','margin_milli','level'):assert np.array_equal(a[fld],z[fld])
            assert np.array_equal(a['backup'][known&new],z['backup'][known&new]);assert set(np.flatnonzero(known&~new))==set(v['dropped']);i=v['added'];assert np.flatnonzero(new&~known).tolist()==[i]
            assert known.sum()==new.sum()+1 and new.sum()==v['new_total'] and brief['primary']==orig['primary']==v['new_b'] and int(new.sum())>=row['lower']
            if k=='fixed':assert np.array_equal(a['S'],z['S'])
            terms=[old.eye(tuple(q.tolist()),tuple(y.tolist()),int(h),int(o)) for q,y,h,o in zip(z['base'][i],z['backup'][i],z['area'][i],z['overlap'][i])]
            left=sum(t[1] for t in terms);right=sum(t[2] for t in terms);actual=sum(t[3] for t in terms)
            if k=='interior':assert left<actual<right
            else:assert actual in (left,right)
            # Stronger economic claim follows only when the displayed lower bound is met.
            assert old.floor(Fraction(v['slot_value']))>v['L'] and old.ceil(Fraction(v['slot_value']))<=v['U'];total[k]+=1;total['verified']+=1
    vals=dict(passed=True,counts=dict(total),sha256=sha(fp),seconds=time.perf_counter()-start);(V/'results'/(tag+'_review.json')).write_text(json.dumps(vals,indent=2));print(vals)
if __name__=='__main__':run(sys.argv[1]=='pilot')

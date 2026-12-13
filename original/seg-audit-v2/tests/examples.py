"""Verify the two example pairs with no model, image, original hidden counts or solver.
The reader learns b from either packet. This never proves the actual organizer's J.
"""
from pathlib import Path
import sys,importlib.util,json,math,hashlib
import numpy as np
V=Path(__file__).resolve().parents[1];base=V.parent
spec=importlib.util.spec_from_file_location('ep',V/'tests/second_endpoints.py');ep=importlib.util.module_from_spec(spec);spec.loader.exec_module(ep)

def pair(paths,task,expected_b,m,removed,added):
    old,new=[base/p for p in paths];gm=ep.geom
    left,right=gm.verify(old),gm.verify(new);b=left['primary'];assert b==right['primary']==expected_b and b+left['extra']==m and b+right['extra']==m-1
    with np.load(old,allow_pickle=False) as z:A=dict(z)
    with np.load(new,allow_pickle=False) as z:B=dict(z)
    for k in ('s','base','level','area','overlap','margin_milli'):assert np.array_equal(A[k],B[k])
    w=A['backup'][:,0,0]>=0;t=B['backup'][:,0,0]>=0;assert np.flatnonzero(w&~t).tolist()==removed and np.flatnonzero(~w&t).tolist()==[added]
    both=w&t;assert np.array_equal(A['backup'][both],B['backup'][both]);assert int(both.sum())==m-2
    r=ep.endpoints(old);assert r['full']==math.comb(m,2)*(len(w)-m) and r['left']['successful']==r['right']['successful']==0
    eye=[gm.eye(tuple(x.tolist()),tuple(y.tolist()),int(h),int(o)) for x,y,h,o in zip(B['base'][added],B['backup'][added],B['area'][added],B['overlap'][added])]
    _,low,high,obs=[sum(t)/len(t)for t in zip(*eye)];assert low<obs<high
    print(json.dumps(dict(task=task,b=b,original=m,alternative=m-1,identical_retained=int(both.sum()),local_candidates=r['full'],endpoint_hits=0,interior_verified=True)))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    pair(['seg-audit/results/witnesses/public_two/pilot_final_counts/104.npz','seg-audit-v2/packets/sweep_all/pilot/interior/104.npz'],104,148,155,[8,36],92)
    pair(['seg-audit-v2/packets/organizer/transfer/102.npz','seg-audit-v2/packets/recovery_full/transfer/fill/0/102.npz'],102,163,168,[17,217],28)

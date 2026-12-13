"""Recover the Figure 2 input locally from authorized arrays. No network access."""
from pathlib import Path
from fractions import Fraction as F
import argparse,numpy as np,json,sys
P=Path(__file__).resolve().parents[1];sys.path[:0]=[str(P/'original/seg-audit/tests'),str(P/'original/seg-audit-v2/src')]
from outside import unpack,verify

def main(V,dest):
 if not __debug__:raise RuntimeError('Enable assertions')
 cases=V/'packets/confirm';a,b=np.unpackbits(np.load(V/'data/confirm_pred.npy',mmap_mode='r')[66,[1,2],0],axis=-1);r=np.unpackbits(np.load(V/'data/confirm_initial.npy',mmap_mode='r')[66,0],axis=-1);y=np.unpackbits(np.load(cases/'geometry/strict/33.shape.npz')['Y'],axis=-1).squeeze()
 assert a.shape==b.shape==y.shape==r.shape==(320,320) and (int((y&r).sum()),int(y.sum()),int(r.sum()))==(2541,2563,2714)
 before=cases/'joint/33.npz';after=cases/'geometry/strict/33.npz';v=unpack(before);q=unpack(after)
 assert verify(before)['primary']==verify(after)['primary']==151 and (v['visible'].sum(),q['visible'].sum())==(157,156)
 assert np.flatnonzero(v['visible']^q['visible']).tolist()==[41,63,66]
 assert np.array_equal(v['packet']['base'],q['packet']['base']) and np.array_equal(q['packet']['backup'][66,0],np.bincount((a+2*b+4*r)[y.astype(bool)],minlength=8))
 record=next(s for s in map(json.loads,(V/'results/confirm_spatial.jsonl').read_text(encoding='utf8').splitlines()) if s['task']==33)['cert']['strict'];l,_,u=v['values'][66];val=q['values'][66][1];assert val==F(record['slot_value'])==F(510743350,252629072993)
 dest.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest,A=a,B=b,R=r,Y=y,vals=[float(l),record['L']/1e12,float(val),record['U']/1e12,float(u)])
 print('Verified setting 33. Removed 41, 63, inserted 66. K=151, releases 157 and 156. Loss interval and realized value:',np.load(dest)['vals'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('v3',type=Path);p.add_argument('dest',type=Path);a=p.parse_args();main(a.v3,a.dest)

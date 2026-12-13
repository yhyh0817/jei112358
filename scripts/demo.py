"""Exact six-image demonstration plus optional frozen C17 batch scanner.
Usage: python scripts/demo.py [--build --cc "zig cc"] [--packet /dir/33.npz].
"""
from pathlib import Path
import argparse,os,sys,itertools as it,math,subprocess,shlex,json
from fractions import Fraction as F
P=Path(__file__).resolve().parents[1];D=P/'original';S=D/'seg-audit-v2';V=D/'seg-audit-v4';B=P/'build';os.environ['V2']=str(B)
sys.path[:0]=[str(S/'src'),str(D/'seg-audit/tests')]
def demo():
 # Each of the 20 quota-preserving reference changes is valid. Losses are
 # nonnegative, so the all-changed assignment attains the maximum.
 caps=(6,6,8,8,8,0);sets=[q for k in range(7) for q in it.combinations(range(6),k)];valid=[q for q in sets if sum(1 if i<3 else -1 for i in q)==0];assert len(valid)==20
 def k(t):return next((len(q) for q in sets if sum(t[i]for i in q)>=15),7)
 curve=[]
 for y in range(9):
  t=(6,6,3,3,y,0);b=k(t);best=next(q for q in sets if k([t[i] if i in q else 0 for i in range(6)])==b and k([t[i] if i in q else caps[i] for i in range(6)])==b)
  curve.append((y,b,len(best)));print('saving %d   K=%d   J=%d   rows'%(y,b,len(best)),[i+1 for i in best])
 assert [x[2] for x in curve]==[4]*6+[3,4,4] and {x[1]for x in curve}=={3}
 raw=json.loads((P/'results/v4_pixel_pilot.json').read_text());assert curve==[(r['saving'],r['K'],r['J']) for r in raw['curve']]
 return caps

def build(cc):
 (B/'cache').mkdir(parents=True,exist_ok=True); opt=['-std=c17','-O3','-ffp-contract=off','-shared']+([] if os.name=='nt' else ['-fPIC'])
 command=shlex.split(cc) if not Path(cc).is_file() else [cc];command=command+(['cc'] if len(command)==1 and Path(command[0]).stem=='zig' else [])
 subprocess.run(command+opt+['-I',str(S/'src'),str(V/'src/cached.c'),str(S/'src/swap.c'),'-o',str(B/'cache/sweep.dll')],check=True)

def scan(packet=None):
 import numpy as np
 from sweep import sides,pairs_for,unpack,verify,D as scale,lib
 if packet:
  p=Path(packet);print('packet',verify(p));v=unpack(p)
 else:
  # Scale all rational losses by 25. They are integers in this synthetic instance.
  down=np.array([[0]*6,[0,0,5,5,0,0],[6,6,8,8,8,0]],dtype=np.int64)
  # Sweep takes signed losses bounded by 3*scale. Use exact multiples of 1/25.
  down*=scale//25;v=dict(up=down,down=down,s=np.array([1,1,1,-1,-1,-1],np.int64),visible=np.array([1,1,1,1,0,0],bool),b=3,cut=F(21,25))
 assert 1<v['b']<len(v['s']) and not v['visible'].all();pairs=pairs_for(v['visible']);lo,hi=sides(v);ids=lo.ids
 import ctypes as ct
 lib.cached.argtypes=lib.sweep.argtypes;lib.cached.restype=ct.c_int
 def cached(t,pairs):
  out=np.empty((len(pairs),len(ids)),np.int64);q=np.ascontiguousarray(pairs,np.int32)
  assert lib.cached(t.n,t.m,t.k,int(t.lower),t.rows,t.cells,len(q),q,len(ids),t.lookup,t.l,t.u,t.s,out)==0
  return out[:,t.reverse]
 feasible=0;ends=0;total=0;accepted=[]
 for i in range(0,len(pairs),128):
  part=pairs[i:i+128];l=lo.query(part);u=hi.query(part);assert np.array_equal(l,cached(lo,part)) and np.array_equal(u,cached(hi,part));total+=l.size;feasible+=int((l<=u).sum());ends+=int((((l<=lo.l[ids])&(lo.l[ids]<=u))|((l<=hi.u[ids])&(hi.u[ids]<=u))).sum()) if not packet else 0
  if not packet:
   for z in range(9):
    loss=(8-z)*(scale//25);accepted.extend([z]*int(((l[:,0]<=loss)&(loss<=u[:,0])).sum()))
 print('All batch endpoints agree with cached direct computation.',total,'triples,',feasible,'strict numerical intervals.')
 if not packet:assert ends==0 and accepted==[6]*4;print('Four exchanges accept the same unique integer saving of 6.')
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Enable assertions')
 q=argparse.ArgumentParser();q.add_argument('--build',action='store_true');q.add_argument('--cc',default='cc');q.add_argument('--packet');a=q.parse_args();demo()
 if a.build:build(a.cc)
 if a.build or a.packet:scan(a.packet)

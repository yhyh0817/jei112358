import os,json,hashlib,sys,csv,time,datetime,itertools
from pathlib import Path
import numpy as np
V=Path(os.environ['V3']); R=Path(os.environ['V1']); S=Path(os.environ['V2']);O=V/'results';P=V/'packets';D=V/'data'
def sha(f):
 with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def enc(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,Path):return str(v)
 raise TypeError(type(v))
def save(f,obj):
 with Path(f).open('x',encoding='utf8') as w:json.dump(obj,w,default=enc,indent=2,ensure_ascii=False)
def load(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def lines(f):return [json.loads(x) for x in Path(f).read_text(encoding='utf-8-sig').splitlines() if x]
def emit(f,r):
 with Path(f).open('a',encoding='utf8') as h:print(json.dumps(r,default=enc,ensure_ascii=False),file=h,flush=True)
def readcsv(f):
 with Path(f).open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def writecsv(f,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r));assert fields
 with Path(f).open('x',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,fields);w.writeheader();w.writerows(rows)
def now():return datetime.datetime.now().astimezone().isoformat()
def check(spare=0):
 assert time.time()+spare<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()
 for z in load(V/'protocol/freeze.json'):assert sha(V/'protocol'/Path(z['Path']).name)==z['Hash'].lower()
def freeze(tag,files):
 check();f=V/'protocol'/(tag+'.json');d={str(Path(x).resolve().relative_to(V.parent)):sha(x) for x in files}
 if f.exists():assert load(f)['files']==d
 else:save(f,dict(at=now(),files=d))
def code(A,B,r):return A.astype('uint8')+2*B.astype('uint8')+4*r.astype('uint8')
def hist(c,h):return np.bincount((c+8*h.astype('uint8')).ravel(),minlength=16).reshape(2,8)
def nom(n):return np.random.default_rng(20261212).permutation(np.arange(n)%2)
def keepawake():
 import ctypes as ct
 flag=ct.windll.kernel32.SetThreadExecutionState;flag.argtypes=[ct.c_uint32];flag.restype=ct.c_uint32;assert flag(0x80000001)
check()

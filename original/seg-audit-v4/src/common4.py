"""Utilities confined to the V4 tree. V1--V3 are read-only inputs."""
import os,sys,csv,json,time,hashlib,datetime,random,ctypes as ct,itertools
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
import numpy as np
R,S,V,T=[Path(os.environ[f'V{i}']) for i in range(1,5)]
O=T/'results';P=T/'protocol';BASE=T.parent
SEED=20261213
clock=time.perf_counter
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def remain():return datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()-time.time()
def check(spare=0):
    if remain()<spare:raise TimeoutError('research deadline reserve')
    for x in load(P/'locked.json'):assert sha(P/Path(x['Path']).name)==x['Hash'].lower()
def sha(f):
    with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def readcsv(f):
    with Path(f).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def writecsv(f,a):
    cols=list(dict.fromkeys(k for row in a for k in row));assert cols
    with Path(f).open('x',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=cols); w.writeheader();w.writerows(a)
def load(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def lines(f):
    with Path(f).open(encoding='utf-8-sig') as h:return [json.loads(s) for s in h if s.strip()]
def enc(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x))
def save(f,r):
    with Path(f).open('x',encoding='utf8') as h:json.dump(r,h,ensure_ascii=False,allow_nan=False,indent=2,default=enc)
def emit(f,r):
    with Path(f).open('a',encoding='utf8') as h:print(json.dumps(r,ensure_ascii=False,allow_nan=False,default=enc),file=h,flush=True)
def lock(tag,files):
    check();z={x.relative_to(BASE).as_posix():sha(x) for x in files};f=P/(tag+'.json')
    if f.exists():assert load(f)['files']==z
    else:save(f,dict(at=now(),files=z))
def seed(name):return int.from_bytes(hashlib.sha256((str(SEED)+'/'+str(name)).encode()).digest()[:4],'big')
def awake():
    flag=ct.windll.kernel32.SetThreadExecutionState;flag.argtypes=[ct.c_uint32];flag.restype=ct.c_uint32;assert flag(0x80000001)
def confirm():
    assert load(O/'pilot_pass.json')['passed'];check(60)

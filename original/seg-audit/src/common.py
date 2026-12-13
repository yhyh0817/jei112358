import numpy as np, csv,json,os
from pathlib import Path

def save(name,rows):
    if not rows:raise ValueError('no rows '+name)
    p=Path('results/tables')/(name+'.csv');p.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    return p

def read(name):
    with open(Path('results/tables')/(name+'.csv'),encoding='utf8') as f:return list(csv.DictReader(f))

def normal(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(str(type(x)))
def dump(name,obj):Path(name).write_text(json.dumps(obj,indent=2,default=normal,ensure_ascii=False),encoding='utf8')

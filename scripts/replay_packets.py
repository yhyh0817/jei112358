"""Re-evaluate every numerical interval from the archived input packets. Read only."""
import argparse,hashlib,json,csv,time
from pathlib import Path
import demo
from sweep import sides,pairs_for,unpack,INF,eye
import numpy as np

def main(root):
    if not __debug__: raise RuntimeError('Run without -O')
    data=demo.P/'results'
    inventory=json.loads((data/'v4_full_inventory.json').read_text())
    with (data/'v4_ablation_cases.csv').open(encoding='utf-8-sig',newline='') as f:
        rows={(r['name'],r['mode']):r for r in csv.DictReader(f)}
    assert len(inventory)==253 and len(rows)==506
    keys='total lower upper separate same ends inside_only fixed point'.split()
    totals=np.zeros((2,len(keys)),dtype=np.int64);start=time.perf_counter()
    for num,x in enumerate(inventory,1):
        f=(root/x['source']).resolve();assert root.resolve() in f.parents
        assert hashlib.sha256(f.read_bytes()).hexdigest()==x['sha256'],f
        eye.cache_clear();v=unpack(f);visible=v['visible'];assert (v['n'],int(visible.sum()),v['b'])==(x['n'],x['m'],x['b'])
        pairs=pairs_for(visible);ids=np.flatnonzero(~visible)
        for mode,key in enumerate(('strict','outer')):
            counts=np.zeros(len(keys),np.int64)
            if ids.size:
                lo,hi=sides(v,bool(mode))
                for j in range(0,len(pairs),192):
                    q=pairs[j:j+192];l=lo.query(q);u=hi.query(q)
                    left=l<INF;right=u>-INF;common=l<=u+mode
                    low=(l<=lo.l[ids]) & (hi.l[ids]<=u);high=(l<=lo.u[ids]) & (hi.u[ids]<=u)
                    edge=low|high;primary=v['packet']['S'][q].any(1)
                    assert not (edge & ~common).any()
                    counts+=np.array([l.size]+[int(np.count_nonzero(b)) for b in (left,right,left&right,common,edge,common&~edge,high&~primary[:,None],l==u)])
            exp=rows[(x['name'],key)];assert counts.tolist()==[int(exp[k]) for k in keys],(x['name'],key,counts,exp)
            totals[mode]+=counts
        if num%25==0 or num==253:print(num,'of 253 verified',round(time.perf_counter()-start,1),'s',flush=True)
    print('PASS: 253 input hashes, 506 rows, nine fields each.',keys,totals.tolist())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);main(p.parse_args().archive)

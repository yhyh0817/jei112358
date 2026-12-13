from solver2 import *
from common import read
import csv
from pathlib import Path

def name(m):return '_'.join(str(m[k]) for k in ['family','case','tier','screen'])
def original(family,pilot=False):
    records={x['job']:x for x in read('clock_'+family)}
    for n,item in enumerate(tasks(family)):
        m,g,u,o,H,lim=item;x=records.pop(name(m));assert x['input_hash']==digest(g,u,o,H);m['pilot']=int(n<4);yield item
        if pilot and n==3:return
    assert not records

def measurement():
    rng=np.random.default_rng(764103);results=[];old={k:[] for k in METHODS};assert json.loads((V/'results/unit_small.json').read_text())['passed']
    for f in ('bsds','riga','ima'):
        for item in original(f,True):
            m,g,u,o,H,lim=item;job=name(m);ans={};
            for method in rng.permutation(METHODS):
                z,w=checked(str(method),item);assert z['closed'];ans[str(method)]=z;old[str(method)].append(z['total'])
            assert len(set(z['cost'] for z in ans.values()))==1
            results.append(dict(job=job,at=stamp(),measurements=ans));pj(V/'results/pilot_raw.json',results)
            print(job,ans['C']['cost'],*[k+'=%.2f'%(1e3*ans[k]['total']) for k in METHODS])
    ratios={k:float(np.median(np.divide(old[k],old['R']))) for k in METHODS};passed=min(ratios[k] for k in ('E','C','A'))<1
    pj(V/'results/pilot.json',dict(n=len(results),at=stamp(),vs_R=ratios,passed=bool(passed)));print('med ratio vs R',ratios,'pass',passed)
if __name__=='__main__':measurement()

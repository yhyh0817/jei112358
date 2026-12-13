"""Check all 3,862 rows by full reselection from the input counts, without C libraries."""
from pathlib import Path
import argparse,sys,hashlib,json,csv,time
from collections import Counter
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'original/seg-audit-v4/tests'))
from witness_check import confirm_one,eye,unpack,verify,sha,read,D,ceil,floor
from holes4 import slot_values

def run(root):
    if not __debug__:raise RuntimeError('Enable assertions')
    root=root.resolve();packet_dir=root/'seg-audit-v3';f=root/'seg-audit-v4/results/full_witness.jsonl'
    assert sha(f)=='a4eacc1002582e5465cebc999c5682a2bd5474154d4cd30e64e3fd04cabdc2b2'
    inventory={x['task']:x for x in json.loads((P/'results/v4_full_inventory.json').read_text()) if x['group']=='confirm'}
    records=read(f);assert len(records)==len(inventory)==50
    with (P/'results/v4_full_witness_check.csv').open(encoding='utf-8-sig',newline='')as h:expected=list(csv.DictReader(h))
    holes={(r['task'],*r['drop'],r['add']):r for r in json.loads((P/'results/v4_lattice_proof.json').read_text())['proofs']}
    got=Counter();used=set();n=0;t=time.monotonic()
    for z in records:
        i=z['task'];r=inventory[i];f=(root/r['source']).resolve();assert packet_dir in f.parents and sha(f)==z['sha256']==r['sha256']
        eye.cache_clear();v=unpack(f);assert verify(f)['primary']==r['b']==v['b']
        for item in z['items']:
            key=(i,*item['drop'],item['add']);assert key not in used;used.add(key)
            a=confirm_one(v,item);assert all(b==str(a.get(k,'')) for k,b in expected[n].items()),key
            if a['status']=='unverified':
                h=holes.pop(key);losses,parts,_,_,_=slot_values(v,item['add']);assert parts[0]*parts[1]==h['all_tables'] and len(losses)==h['unique_scores']
                assert not any(ceil(t)>=h['outerL'] and floor(t)<=h['outerU'] for t in losses)
                got['integer exclusion']+=1
            else:got[a['status']]+=1
            n+=1
        if len(used) and (len(used)//500!=(len(used)-len(z['items']))//500):print(n,'candidates verified',round(time.monotonic()-t,2),'s',flush=True)
    assert not holes and n==len(expected)==3862 and got=={'verified':2545,'excluded':1314,'integer exclusion':3}
    print('PASS',dict(got),n,'candidates from',len(inventory),'packets')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);run(p.parse_args().archive)

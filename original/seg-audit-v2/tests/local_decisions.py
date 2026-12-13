"""Reconcile the original scans, the recovery addendum and organizer checks.
No search or private data. By default, read-only. Optional --create refuses replacement.
"""
import sys,csv,hashlib,json,itertools,io,math
from collections import Counter
from pathlib import Path
V=Path(__file__).resolve().parents[1];D=V/'results';R=V.parent/'seg-audit'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(n):return json.loads((D/(n+'.json')).read_text(encoding='utf-8-sig'))
def load(n):
    p=D/(n+'.jsonl');sig=read(n+'_done');assert sha(p)==sig.get('hash',sig.get('sha256'));return [json.loads(q) for q in p.read_text().splitlines()]
def table(n):
    with (D/(n+'.csv')).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def key(r):return r['family'],int(r['task'])
def consolidation():
    assert read('recovery_full_review')['pass_all'];assert read('all_recheck')['passed']
    ext={key(q):q for q in read('recovery_full') if not q['prior_witness'] and q['witnesses']};assert len(ext)==1
    px={key(q):q for q in table('paired_selection')};raw=[json.loads(s) for s in (D/'outside.jsonl').read_text().splitlines()];assert sha(D/'outside.jsonl')==read('outside_review')['sha256'];starts={key(q):q for q in raw}
    meta={(q['selection'],*key(q)):q for q in table('public_cases')};result=[]
    for tag,sel in [('sweep_all','joint'),('joint_public','joint_public'),('joint_extended','joint_extended')]:
        rows=load(tag);selected=[];attr={}
        if tag!='sweep_all':
            assert read(tag+'_checks')['passed'];attr={int(t['j']):t for t in table(tag+'_organizer')};assert len(attr)==138
        for q in rows:
            if q['m']==q['b'] or not q.get('closed',1):continue
            k=key(q);m=meta[(sel,*k)];b=q['b'];size=q['m'];assert q['total']==math.comb(size,2)*(q['n']-size)
            if sel=='joint':
                assert int(px[k]['joint_size'])==size and px[k]['primary']==str(b);assert starts[k]['input_sha256']==q['filehash'];fixed=int(px[k]['fixed_size']);lb=starts[k]['lower']
            else:
                a=attr[k[1]];assert int(a['closed']) and int(a['upper'])==int(a['lower'])==size;fixed=int(a['initial']);lb=q['lower']
            assert b<=lb<=size<=fixed;w=q['witnesses'];prev=m['category'];source=tag;src=R/q['original'];assert sha(src)==q['filehash']
            if k in ext:
                z=ext[k];assert not w and z['input_sha']==q['filehash'] and z['b']==b and z['m']==size and not q['outer_ends'];source='recovery_full';w={'interior':z['witnesses']['fill']}
            assert bool(w)==bool(q['outer']);assert bool(q['outer_ends'])==('endpoints' in w);assert not (w and lb==size)
            cat='endpoint' if 'endpoints' in w else 'interior' if w else 'proved' if lb==size else 'open'
            assert (cat==prev)==(source==tag)
            witness=w.get('endpoints',w.get('interior'));original=src.relative_to(V.parent).as_posix()
            if witness:
                assert sha(V/witness['file'])==witness['sha256'] and witness['new_total']==size-1 and witness['new_b']==b
                file=(V/witness['file']).relative_to(V.parent).as_posix()
            else:file=''
            selected.append(dict(scan=tag,dataset=m['dataset'],target=m['target'],model_a=m['model_a'],model_b=m['model_b'],tier=m['tier'],margin=m['margin'],family=k[0],task=k[1],pilot=q['pilot'],n=q['n'],b=b,fixed=fixed,joint=size,public_lower=lb,triples=q['total'],relaxed_possible=q['outer'],relaxed_endpoints=q['outer_ends'],before=prev,after=cat,has_local_shorter=int(bool(w)),evidence_source=source,original=original,witness=file))
        print(tag,len(selected),dict(Counter(x['after']for x in selected)),sum(x['triples'] for x in selected));result.extend(selected)
    assert len(result)==311;return result

def main():
    assert __debug__;a=consolidation();buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=list(a[0]),lineterminator='\n');w.writeheader();w.writerows(a);bytestr=buf.getvalue().encode('utf-8-sig');path=D/'local_decisions.csv'
    if '--create' in sys.argv:
        with path.open('xb')as fp:fp.write(bytestr)
    assert path.read_bytes()==bytestr
if __name__=='__main__':main()

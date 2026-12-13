"""Full bounded-composition enumeration of every candidate that failed the count constructor."""
import pathlib,sys,itertools,json,csv,random,math,datetime
from fractions import Fraction as F
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from witness_check import T,O,V,unpack,sha,load,read,measure,D,ceil,floor

def compositions(c,n):
    # Each coordinate is a pixel count. Keep every legal vector exactly once.
    if len(c)==1:
        if 0<=n<=c[0]:yield (n,)
        return
    for i in range(max(n-sum(c[1:]),0),min(n,c[0])+1):
        for z in compositions(c[1:],n-i):yield (i,)+z

def trial():
    rng=random.Random(62179);nchecks=0;vectors=0
    for n in range(1,10):
        for _ in range(16):
            cells=[rng.randrange(8) for j in range(n)];base=[cells.count(j) for j in range(8)];seen={}
            for bits in range(1<<n):
                active=[v for j,v in enumerate(cells) if bits>>j&1];p=tuple(active.count(j) for j in range(8));seen.setdefault((sum(p[:4]),sum(p[4:])),set()).add(p)
            for (a,b),items in seen.items():
                q=[x+y for x,y in itertools.product(compositions(base[:4],a),compositions(base[4:],b))];assert len(q)==len(items) and set(q)==items
                nchecks+=1;vectors+=len(items)
    return dict(tables=144,cases=nchecks,checked_vectors=vectors)

def slot_values(v,i):
    p=v['packet'];c=p['base'][i,0].tolist();h=int(p['area'][i,0]);o=int(p['overlap'][i,0]);assert 0<=o<=h and h>0
    A=c[1]+c[3]+c[5]+c[7];B=c[2]+c[3]+c[6]+c[7];t0=sum(c[4:]);nom=F(2*(c[5]+c[7]),A+t0)-F(2*(c[6]+c[7]),B+t0)
    a=list(compositions(c[:4],h-o));b=list(compositions(c[4:],o));values={}
    for x,y in itertools.product(a,b):
        z=x+y;loss=nom-F(2*(z[1]+z[3]+z[5]+z[7]),A+h)+F(2*(z[2]+z[3]+z[6]+z[7]),B+h)
        values.setdefault(v['sign']*loss,z)
    assert (min(values),max(values))==(v['values'][i][0],v['values'][i][2]);return values,(len(a),len(b)),c,h,o

def main(save):
    assert __debug__ and load(O/'full_witness_check.json')['passed'];assert sha(T/'protocol/lattice.md')==load(T/'protocol/lattice_lock.json')['Hash'].lower();unit=trial();print('small',unit,flush=True)
    doc=O/'full_witness.jsonl';assert sha(doc)==load(doc.with_suffix('.json'))['sha256'];seen={};proof=[]
    for row in read(doc):
        for r in row['items']:
            if r['method']!='empty_fixed':continue
            f=V/row['source'];assert sha(f)==row['sha256'];v=unpack(f);i=r['add'];task=r['task'];key=(task,i);assert r['tier']==2
            if key not in seen:seen[key]=slot_values(v,i)
            values,(n0,n1),counts,h,o=seen[key];left=max(x for x in values if ceil(x)<r['outerL']);right=min(x for x in values if floor(x)>r['outerU']);between=sum(ceil(x)>=r['outerL'] and floor(x)<=r['outerU'] for x in values)
            assert not between and not any(left<x<right for x in values)
            W=v['visible'].copy();W[r['drop']]=False;W[i]=True
            a,_=measure(v,W,i,left,True,True);b,_=measure(v,W,i,right,False,True);assert a>=0 and b<0
            detail=dict(task=task,drop=r['drop'],add=i,base=counts,area=h,overlap=o,outerL=r['outerL'],outerU=r['outerU'],outside_tables=n0,inside_tables=n1,all_tables=n0*n1,unique_scores=len(values),relaxed_hits=between,below=str(left),above=str(right),lower_slack=a,upper_slack=b,below_cells=list(values[left]),above_cells=list(values[right]),excluded=True)
            proof.append(detail);print(task,r['drop'],i,n0*n1,len(values),float(left),r['outerL']/D,r['outerU']/D,float(right),a,b)
    assert len(proof)==load(O/'full_witness_check.json')['unverified']==3
    result=dict(passed=True,unit=unit,excluded=len(proof),slots=len(seen),proofs=proof,distinct_tables=sum(math.prod(z[1]) for z in seen.values()),table_triple_pairs=sum(t['all_tables'] for t in proof));f=O/'lattice_proof.json'
    if save:
        with f.open('x',encoding='utf8') as h:json.dump(result,h,indent=2)
    else:assert result==load(f)
    print('PASS',len(proof),'integer gaps')
if __name__=='__main__':main('--save' in sys.argv)

"""Read-only quick check of the targeted worlds and an accepted and rejected real case. No training or DLL."""
import sys,pathlib,csv,itertools,json
from fractions import Fraction as F
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from witness_check import O,V,read,load,sha,confirm_one,verify,unpack

def small(old):
    px,area,base0,cap,prefix=(20,17,4,3,"pixel4x5") if old else (30,25,6,4,"pixel")
    # Independent reduced computation. Equal areas, nonnegative losses and an allowed all-row switch.
    # Hence the most damaging reassignment switches every row. Only total savings matter here.
    case=load(O/f'{prefix}_pilot.json');masks=list(csv.DictReader((O/f'{prefix}_masks.csv').open(encoding='utf-8-sig')));caps=[]
    def setof(s):return {i for i,c in enumerate(s.replace('/','')) if c=='1'}
    for j in range(6):
        a=[r for r in masks if int(r['row'])==j+1];counts={int(r['loss_units']):int(r['count']) for r in a}
        A,B=map(setof,[a[0]['A'],a[0]['B']]);assert len(A)==len(B)==area
        observed={};d=area-len(A&B)
        for rem in itertools.combinations(range(px),px-area):
            Y=set(range(px))-set(rem);loss=d-len(A&Y)+len(B&Y);observed[loss]=observed.get(loss,0)+1
        assert observed==counts and min(counts)==0;caps.append(max(counts))
    assert caps==([4,4,6,6,6,0] if old else [6,6,8,8,8,0])
    required=sum(caps)-int(F(sum(caps),2)+F(6*area,50));assert required==(11 if old else 15)
    def k(values):
        for m in range(7):
            if any(sum(q)>=required for q in itertools.combinations(values,m)):return m
        return 7
    def js(v):
        possible=[]
        for t in range(64):
            left=k([s if t>>j&1 else 0 for j,s in enumerate(v)])
            right=k([s if t>>j&1 else caps[j] for j,s in enumerate(v)])
            if left==right==3:possible.append(t.bit_count())
        return min(possible)
    costs=[]
    for x in case['curve']:
        Y=setof(x['example']);A,B=map(setof,[(next(a for a in masks if a['row']=='5'))[v] for v in ('A','B')]);assert len(Y)==area and cap-len(A&Y)+len(B&Y)==x['loss']
        v=[base0,base0,3,3,x['saving'],0];assert k(v)==x['K']==3 and js(v)==x['J'];costs.append(js(v))
    assert costs==([4,4,4,4,3,3,3] if old else [4,4,4,4,4,4,3,4,4]);print('Six-image check: K=3, J values',costs)

def large():
    data=next(v for v in read(O/'full_witness.jsonl') if v['task']==33);p=V/data['source'];assert sha(p)==data['sha256'];v=unpack(p);orig=verify(p);assert orig['primary']==151 and orig['extra']==6
    items=data['items'];assert len(items)==79 and sum(x['method']=='conflict' for x in items)==12 and not any(x['endpoint'] for x in items)
    accepted=next(x for x in items if x['drop']==[41,63] and x['add']==66);rejected=next(x for x in items if x['method']=='conflict')
    for r in [accepted,rejected]:
        record=confirm_one(v,r);print('Case 33:',r['drop'],'->',r['add'],record['status'],'at',record['value'],'two slacks',record['challenger_slack'],record['primary_slack'])
    assert accepted['counts'] is not None and len(accepted['counts'])==8
if __name__=='__main__':
    if not __debug__:raise ValueError('Run with assertions')
    small(True);small(False);large()

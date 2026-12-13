"""Read only a primary-only anonymous count packet. Independently confirm both reported endpoints."""
from fractions import Fraction as F
from pathlib import Path
import sys,json,time,csv
import numpy as np
from public_geometry import eye,possible,floor,ceil
ROOT=Path('results/witnesses/public_two');D=Path('results/tables')

def verify(v):
    with np.load(v,allow_pickle=False)as f:
        assert set(f.files)=={'base','backup','area','overlap','s','S','margin_milli','level','low','high'}
        A,H,Y,O,s,S,delta,t,lower,upper=(f[k]for k in ('base','backup','area','overlap','s','S','margin_milli','level','low','high'))
    n,d,c=A.shape;assert c==8 and n<=10000 and d in (1,2);assert H.shape==A.shape and Y.shape==O.shape==(n,d) and S.shape==s.shape==(n,)
    assert S.dtype==bool and np.isin(s,[-1,1]).all() and (H[~S]==-1).all() and (H[S]>=0).all() and S.sum()==upper
    assert int(t)in (0,1,2) and int(delta)in(0,1,20);assert (Y>=0).all()if t>0 else(Y==-1).all();assert (O>=0).all()if t>1 else(O==-1).all()
    terms=[]
    for a,h,y,o in zip(A,H,Y,O):
        points=[eye(tuple(v.tolist()),tuple(u.tolist()),int(yy),int(oo))for v,u,yy,oo in zip(a,h,y,o)]
        terms.append(tuple(sum(q,F(0))/d if q[0] is not None else None for q in zip(*points)))
    gap=sum(q[0]for q in terms);assert gap!=0;cut=abs(gap)+F(n*int(delta),1000);loss=[]
    for a,l,h,y in terms:
        lo,hi=(a-h,a-l)if gap>0 else(l-a,h-a);actual=None if y is None else(a-y if gap>0 else y-a)
        loss.append((lo if actual is None else actual,hi if actual is None else actual,hi))
    L=np.array([[floor(x)for x in q]for q in loss],np.int64).T;U=np.array([[ceil(x)for x in q]for q in loss],np.int64).T
    assert 0<=lower<=upper<=n
    for j,k in enumerate([int(lower),int(upper)]):
        assert not possible(L[j],L[2],s,ceil(cut),k-1),(v,j,'one less')
        assert possible(U[j],U[2],s,floor(cut),k),(v,j,'stated size')
    return dict(task=int(v.stem),low=int(lower),high=int(upper),n=n)

def render():
    with (D/'review_two_cases.csv').open(encoding='utf-8-sig')as f:cases=list(csv.DictReader(f))
    for x in cases:
        family=x['family'];name=x['task']+'.npz';source=ROOT/(family+('_split_counts'if family=='pilot'else '_counts'))/name;dest=ROOT/(family+'_primary_only');dest.mkdir(exist_ok=True)
        with np.load(source)as z:
            raw={k:z[k] for k in ('base','backup','area','overlap','s','S','margin_milli','level')};raw['backup'][~raw['S']]=-1
        np.savez_compressed(dest/name,**raw,low=int(x['public_min']),high=int(x['primary']))
    assert len(cases)==288

def run():
    start=time.perf_counter();out=[]
    for label,count in [('pilot',72),('ima',78),('transfer',138)]:
        records=[verify(p)for p in sorted((ROOT/(label+'_primary_only')).glob('*.npz'))];assert len(records)==count
        print(label,len(records),sum(x['low']!=x['high']for x in records),round(time.perf_counter()-start,1));out.extend(dict(family=label,**r)for r in records)
    report=dict(status='PASS',packets=len(out),both_endpoints=2*len(out),observations=sum(r['n']for r in out),ambiguous=sum(x['low']!=x['high']for x in out),seconds=time.perf_counter()-start,checks=out)
    (D/'review_pixel_endpoints.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items()if k!='checks'})
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='export':render()
    elif sys.argv[1]=='verify':run()
    else:print(verify(Path(sys.argv[1])))

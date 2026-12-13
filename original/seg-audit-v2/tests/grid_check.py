"""Check sample decisions by subset enumeration, then replay every extra disk witness."""
import sys,json,csv,math,itertools,random
from pathlib import Path
import numpy as np
from grid import feedback,G,sample,OUT,V,R,filehash,verify,unpack,ends,move_path,loss,interval_one,floor,ceil,eye
from outside import tau,F

def small():
    rg=np.random.default_rng(31871);count=0
    for ix in range(120):
        n=3+(ix%5);s=rg.permutation(np.where(np.arange(n)%2,-1,1));l=rg.integers(-3,4,n);u=l+rg.integers(1,19,n);y=rg.integers(l,u+1);i=ix%n;k=1+ix%(n-1);H=int(rg.integers(0,26));y1=np.where(np.arange(n)%2,y,l);y2=np.where(np.arange(n)%2,y,u)
        low=tau(y1,u,s,H,k-1,i,30);hi=tau(y2,u,s,H,k,i,30);X=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool);Q=X[X@s==0];sz=X.sum(1);N=int(u[i]-l[i]);answers=[]
        for p in range(N+1):
            score=int(l[i]+p)
            def test(row,m):
                t=row.copy();t[i]=score;return bool((((np.where(X[sz<=m],t,u)@Q.T).max(1))<=H).any())
            a=test(y1,k-1);b=test(y2,k);assert a==(score<=low) and b==(score<=hi);answers.append(-1 if a else 0 if b else 1);count+=1
        z=feedback(N,lambda j:answers[j]);assert (z is not None)==(0 in answers)
        seen=set()
        for g in G:
            pairs=sample(N,g);assert seen<=pairs and 0 in pairs and N in pairs;seen=pairs
            assert any(answers[p]==0 for p in pairs)==any(low<int(l[i])+p<=hi for p in pairs)
    (OUT/'grid_unit.json').write_text(json.dumps(dict(passed=True,cases=120,points=count),indent=2));print('small passed',count)

def load(tag):
    f=OUT/(tag+'.jsonl');h=json.loads((OUT/(tag+'_done.json')).read_text());assert filehash(f)==h.get('sha256',h.get('hash'));return [json.loads(line) for line in f.read_text().splitlines()]

def review(mode):
    rows=load(mode);assert len(rows)==(8 if mode=='grid_pilot' else 203)
    src={(r['family'],r['task']):r for tag in ('sweep_all','joint_public') for r in load(tag)};tested=0;results=[]
    for q in rows:
        x=src[q['family'],q['task']];assert x['m']>x['b'] and x.get('closed',1) and bool(x['witnesses'])==bool(q['interval']);assert x['outer']==q['outer']
        if not q['witnesses']:continue
        eye.cache_clear();path=R/x['original'];v=unpack(path);assert filehash(path)==x['filehash'];origin=v['packet'];assert verify(path)['primary']==x['b']
        for method,w in q['witnesses'].items():
            fp=V/w['file'];assert filehash(fp)==w['sha256'];report=verify(fp);assert report['primary']==x['b'] and report['extra']==x['m']-x['b']-1
            with np.load(fp) as z:new=dict(z)
            for k in ('base','area','overlap','s','level','margin_milli'):assert np.array_equal(origin[k],new[k])
            a=v['visible'];b=new['backup'][:,0,0]>=0;i=w['added'];assert np.array_equal(origin['backup'][a&b],new['backup'][a&b]);assert list(np.flatnonzero(b&~a))==[i] and list(np.flatnonzero(a&~b))==w['dropped']
            gen,n=move_path(v,i,*ends(v,i));assert n==w['length'] and np.array_equal(gen(w['step']),new['backup'][i]);assert loss(v,i,new['backup'][i])==F(w['slot_value']);L,U=interval_one(v,*w['dropped'],i)
            if method=='grid':assert any(w['step']==j*n//(q['grid']-1) for j in range(q['grid']))
            else:
                l,h=0,n
                for step in range(15):
                    mid=(l+h)//2;value=loss(v,i,gen(mid))
                    if floor(value)<=L:l=mid
                    elif ceil(value)>U:h=mid
                    else:break
                else:raise ValueError('bisection not reproduced')
                assert mid==w['step']
            tested+=1
    for tag in ('sweep_all','joint_public'):
        for omit in (0,1):
            a=[q for q in rows if q['tag']==tag and not (omit and q['pilot'])]
            if not a:continue
            if not omit:assert len(a)==(8 if mode=='grid_pilot' else 99 if tag=='sweep_all' else 104)
            for k in (*G,'feedback'):
                hit=lambda q:q['feedback']==1 if k=='feedback' else (q['grid'] or 1000)<=k
                maybe=lambda q:hit(q) if k=='feedback' else (q['outer_grid'] or 1000)<=k
                results.append(dict(tag=tag,omit_pilot=omit,n=len(a),k=k,baseline=sum(map(hit,a)),interval=sum(z['interval'] for z in a),interval_only=sum(z['interval'] and not hit(z) for z in a),baseline_only=sum(hit(z) and not z['interval'] for z in a),outer_hit=sum(map(maybe,a)) if k!='feedback' else None,robust_only=sum(z['interval'] and not maybe(z) for z in a) if k!='feedback' else None))
    with (OUT/(mode+'_results.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    print(mode,len(rows),tested);(OUT/(mode+'_review.json')).write_text(json.dumps(dict(passed=True,cases=len(rows),witnesses=tested),indent=2))
if __name__=='__main__':
    if sys.argv[1]=='unit':small()
    else:review('grid_'+sys.argv[1])

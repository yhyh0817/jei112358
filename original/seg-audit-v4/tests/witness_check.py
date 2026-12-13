"""Run with -I -B. Uses only public packet parsing from V1/V2. No V4 producer, rank-update code or compiled search."""
import pathlib,sys,time,hashlib,json,csv,itertools,datetime,os
from fractions import Fraction as F
from collections import Counter
import numpy as np
T=pathlib.Path(__file__).resolve().parents[1];V=T.parent/'seg-audit-v3';O=T/'results'
sys.path[:0]=[str(T.parent/'seg-audit/tests'),str(T.parent/'seg-audit-v2/src')]
from outside import unpack,verify,eye,ceil,floor,D

def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def load(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def read(f):return [json.loads(s) for s in f.read_text(encoding='utf8').splitlines()]
def measure(v,W,i,x,lower,relax=False,save_set=False):
    down=lower!=relax;bound=ceil(v['cut']) if down else floor(v['cut']);l,g,u=v['down'] if down else v['up'];s=v['s'];k=v['b']-int(lower)
    y=np.where(W,g,l if lower else u);y[i]=floor(x) if down else ceil(x);assert (l<=y).all() and (y<=u).all()
    # Rebuild every price from this value and use full selection, without ranking update tables.
    price=np.unique(np.concatenate((y*s,u*s)));z=price[:,None]*s;A=np.maximum(u-z,0);benefit=A-np.maximum(y-z,0)
    costs=A.sum(1)-np.partition(benefit,len(u)-k,axis=1)[:,-k:].sum(1);q=int(costs.argmin());slack=int(bound-costs[q]);subset=[]
    if save_set:
        assert not lower and slack>=0
        chosen=np.flatnonzero(W);best=chosen[np.argsort(-benefit[q,chosen],kind='stable')[:k]];assert len(best)==k
        w=u.copy();w[best]=y[best];up,down=[np.sort(w[s==sign])[::-1] for sign in [1,-1]];r=min(len(up),len(down));value=int(np.maximum(0,up[:r]+down[:r]).sum())
        assert value<=int(costs[q])<=bound;subset=sorted(best.tolist())
    return slack,subset

def actual(v,i,z):
    p=v['packet'];base=list(map(int,p['base'][i,0]));h=int(p['area'][i,0]);o=int(p['overlap'][i,0]);assert len(z)==8 and all(type(k)==int and 0<=k<=m for k,m in zip(z,base))
    assert (h<0 or sum(z)==h) and (o<0 or sum(z[4:])==o)
    def dice(y,bit):
        a=sum(x for j,x in enumerate(base) if j&bit);u=sum(x for j,x in enumerate(y) if j&bit);return F(2*u,a+sum(y)) if a+sum(y) else F(1)
    def score(y):return dice(y,1)-dice(y,2)
    x=v['sign']*(score([0]*4+base[4:])-score(z));l,_,u=v['values'][i];assert l<=x<=u
    return x

def confirm_one(v,r):
    a,b=r['drop'];i=r['add'];W=v['visible'].copy();assert W[a] and W[b] and a<b and not W[i];W[[a,b]]=False;W[i]=True
    assert int(W.sum())==int(v['visible'].sum())-1 and int(W.sum())>=v['b']
    l,_,u=v['values'][i];L,U=r['L'],r['U'];xlo,_=measure(v,W,i,u,True);xhi,_=measure(v,W,i,l,False);assert xlo<0 and xhi>=0
    edge=(l*D>=L and l*D<=U) or (u*D>=L and u*D<=U);assert edge==r['endpoint']
    out=dict(task=r['task'],drop=a,drop2=b,add=i,tier=r['tier'],method=r['method'],ends=int(edge),lower_at_max=xlo,upper_at_min=xhi)
    if r['method']=='conflict':
        mid=r['mid'];x=F(mid,D);assert L>U and r['outerU']<mid<r['outerL'] and l<x<u
        low,_=measure(v,W,i,x,True,True);high,_=measure(v,W,i,x,False,True);assert low>=0 and high<0,(r,low,high)
        out.update(value=str(x),challenger_slack=low,primary_slack=high,outer_gap=r['outerL']-r['outerU'],status='excluded',proof='')
    else:
        assert L<=U
        if r['counts'] is None:
            assert r['method'] in ['unresolved','empty_fixed'];out.update(status='unverified');return out
        x=actual(v,i,r['counts']);assert L<=x*D<=U
        low,_=measure(v,W,i,x,True);high,S=measure(v,W,i,x,False,False,True);assert low<0 and high>=0
        out.update(value=str(x),challenger_slack=low,primary_slack=high,outer_gap=r['outerL']-r['outerU'],status='verified',proof=' '.join(map(str,S)))
    return out

def run(stage,save):
    assert __debug__;f=O/f'{stage}_witness.jsonl';meta=load(f.with_suffix('.json'));assert sha(f)==meta['sha256'];rows=read(f);pilot=stage=='pilot';assert pilot or stage=='full';g='forus' if pilot else 'confirm';log=read(V/f'results/{g}_read.jsonl');info={x['task']:x for x in log if x['m']>x['b']}
    assert len(rows)==len(info)==(3 if pilot else 50) and len({z['task'] for z in rows})==len(rows)
    ref={} if pilot else {int(s['name'].split('-')[1]):s['strict'] for s in read(O/'full_ablation.jsonl') if s['name'].startswith('confirm-')}
    out=[];tic=time.perf_counter();gaps=set();results=[]
    for idx,z in enumerate(rows):
        if save:assert time.time()+120<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()
        q=z['task'];src=info[q];p=V/z['source'];assert src['source']==z['source'] and sha(p)==z['sha256']==src['study']['filehash']
        eye.cache_clear();v=unpack(p);assert verify(p)['primary']==v['b']==src['b'];data=z['items'];assert len(data)==len({(*s['drop'],s['add']) for s in data})
        yes=sum(r['L']<=r['U'] for r in data);assert yes==src['study']['strict'];assert sum(r['endpoint'] for r in data)==src['study']['strict_ends']
        if not pilot:assert len(data)==ref[q]['separate'] and yes==ref[q]['same']
        subset=[]
        for r in data:
            assert q==r['task'] and r['tier']==int(v['packet']['level']);a=confirm_one(v,r);out.append(a);subset.append(a)
        if any(x['status']=='unverified' for x in subset):gaps.add(q)
        results.append(dict(task=q,solved=any(x['status']=='verified' for x in subset),candidate=yes>0,interior=any(x['status']=='verified' and not x['ends'] for x in subset) and not src['study']['outer_ends']))
        if (idx+1)%10==0:print(stage,'checked tasks',idx+1,'candidates',len(out),round(time.perf_counter()-tic,2),flush=True)
    assert len(out)==meta['candidates'];c=Counter(x['status'] for x in out);assert not pilot or not gaps
    r=dict(passed=True,at=datetime.datetime.now().astimezone().isoformat(),stage=stage,tasks=len(rows),checked=len(out),verified=c['verified'],excluded=c['excluded'],unverified=c['unverified'],remaining=sorted(gaps),methods=dict(Counter(x['method'] for x in out)),by_tier=[dict(Counter(x['status'] for x in out if x['tier']==t)) for t in [0,1,2]],endpoints=sum(x['ends'] and x['status']=='verified' for x in out),positive_tasks=sum(x['solved'] for x in results),interior_tasks=sum(x['interior'] for x in results),conflict_tasks=len(set(x['task'] for x in out if x['status']=='excluded')),seconds=time.perf_counter()-tic)
    a=O/f'{stage}_witness_check.csv';b=O/f'{stage}_witness_check.json'
    if save:
        with a.open('x',encoding='utf-8-sig',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for t in out for k in t)));w.writeheader();w.writerows(out)
        r['csv_sha256']=sha(a)
        with b.open('x',encoding='utf8') as h:json.dump(r,h,indent=2)
    else:
        prior=load(b);assert sha(a)==prior['csv_sha256'];assert all(prior[k]==x for k,x in r.items() if k not in ['at','seconds'])
        with a.open(encoding='utf-8-sig',newline='') as h:
            table=list(csv.DictReader(h));assert len(table)==len(out);assert all(all(v==str(x.get(k,'')) for k,v in z.items()) for z,x in zip(table,out))
    print(r)
if __name__=='__main__':run(sys.argv[1],'--save' in sys.argv)

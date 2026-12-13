"""Recovery of integer counts for recorded failures only. Never reads true hidden counts."""
from sweep import OUT,V,pairs_for,sides
from external import R,filehash
from outside import F,D,eye,floor,ceil,unpack,interval_one,verify
from realize import lift,loss,move_path,ends,reconstruct
import itertools,json,math,sys,datetime
import numpy as np

def fill(cap,h,c,a,b,low,high):
    """Solve low <= c+a*p+b*q <= high exactly for one 2x2 stratum."""
    y,x,z,w=map(int,cap);h=int(h);mult=math.lcm(*[F(t).denominator for t in (c,a,b,low,high)])
    c,a,b,low,high=(int(F(t)*mult) for t in (c,a,b,low,high));assert b!=0
    if b<0:c,a,b,low,high=-c,-a,-b,-high,-low
    for p in range(max(0,h-y-z),min(h,x+w)+1):
        i0=max(0,p-x);i1=min(p,w);j0=max(0,h-p-y);j1=min(h-p,z)
        q=max(i0+j0,-((c+a*p-low)//b));qmax=min(i1+j1,(high-c-a*p)//b)
        if q<=qmax:
            i=max(i0,q-j1);j=q-i;assert i0<=i<=i1 and j0<=j<=j1
            return (h-p-j,p-i,j,i)
    return None

def bisect(v,i,L,U,reverse):
    X,Y=ends(v,i);gen,n=move_path(v,i,Y,X) if reverse else move_path(v,i,X,Y)
    get=lambda k:gen(n-k) if reverse else gen(k)
    a,b=0,n
    while b-a>1:
        m=(a+b)//2;q=get(m);value=loss(v,i,q)
        if floor(value)>L and ceil(value)<=U:return q,[]
        if floor(value)<=L:a=m
        else:b=m
    return None,[get(a),get(b)]

def adjust(v,i,L,U,edge):
    P=v['packet'];d=len(edge);sgn=v['sign'];base=loss(v,i,edge)
    for e,(cell,sub) in enumerate(zip(P['base'][i],edge)):
        h=int(sub.sum());aa=int(cell[1::2].sum());bb=int(cell[[2,3,6,7]].sum());a=F(-2*sgn,d*max(1,aa+h));b=F(2*sgn,d*max(1,bb+h))
        for idx in ([0,4] if P['overlap'][i,e]<0 else [0],[4] if P['overlap'][i,e]>=0 else []):
            if not idx:continue
            cap=sum((cell[k:k+4] for k in idx));cur=sum((sub[k:k+4] for k in idx));p=int(cur[1]+cur[3]);q=int(cur[2]+cur[3]);c=base-a*p-b*q
            res=fill(cap,int(cur.sum()),c,a,b,F(L+1,D),F(U,D))
            if res is None:continue
            y=edge.copy();remaining=np.array(res,np.int64)
            for k in idx:
                part=np.minimum(remaining,cell[k:k+4]);remaining-=part;y[e,k:k+4]=part
            assert not remaining.any();val=loss(v,i,y);assert floor(val)>L and ceil(val)<=U
            return y
    return None

def unit():
    import random
    rng=random.Random(198635);allcount=hit=0
    for case in range(260):
        cap=[rng.randrange(5) for _ in range(4)];h=rng.randrange(sum(cap)+1);c=F(rng.randrange(-10,11),29);a=F(rng.choice([-2,2]),rng.randrange(1,24));b=F(-2 if a>0 else 2,rng.randrange(1,23))
        scores={z:c+a*(z[1]+z[3])+b*(z[2]+z[3]) for z in itertools.product(*[range(m+1) for m in cap]) if sum(z)==h}
        for _ in range(12):
            mid=rng.choice(list(scores.values()))+F(rng.randint(-6,6),113);l=mid-F(rng.randrange(5),73);u=mid+F(rng.randrange(5),73);res=fill(cap,h,c,a,b,l,u);ok=any(l<=x<=u for x in scores.values());assert ok==(res is not None)
            if ok:assert l<=scores[res]<=u;hit+=1
            allcount+=1
    meta=dict(passed=True,tables=260,queries=allcount,successful=hit);print(meta);(OUT/'recovery_unit.json').write_text(json.dumps(meta,indent=2))

def work(r,mode):
    f=R/r['original'];assert filehash(f)==r['filehash'];v=unpack(f);assert verify(f)['primary']==v['b'];eye.cache_clear();w=v['visible'];P=pairs_for(w);ids=np.flatnonzero(~w);aa,cc=sides(v);seen=[];hits=0
    for offset in range(0,len(P),384):
        pair=P[offset:offset+384];lo,hi=aa.query(pair),cc.query(pair);idx=ids[None,:]
        end=((aa.l[idx]>=lo)&(cc.l[idx]<=hi))|((aa.u[idx]>=lo)&(cc.u[idx]<=hi))
        for x,y in np.argwhere((lo<=hi)&~end):
            j,k=map(int,pair[x]);i=int(ids[y]);tr=(j,k,i);L,U=interval_one(v,*tr);first=lift(v,i,L,U,'inside')
            if first is not None:
                assert len(seen)==r['lift_fail'];return seen
            z,bracket=bisect(v,i,L,U,False);assert z is None
            rev,_=bisect(v,i,L,U,True);alt=next((w for edge in bracket if (w:=adjust(v,i,L,U,edge)) is not None),None)
            item=dict(task=r['task'],family=r['family'],original=str(f),input_sha=r['filehash'],closed=r.get('closed',1),prior_witness=int(bool(r['witnesses'])),prior_ends=r['outer_ends'],triple=tr,b=v['b'],m=r['m'],L=L,U=U,level=int(v['packet']['level']),witnesses={})
            for kind,res in [('reverse',rev),('fill',alt)]:
                if res is None:continue
                save=V/'packets'/mode/r['family']/kind/str(len(seen))/f.name;assert not save.exists();d=reconstruct(v,tr,res,'interior',(L,U),save);item['witnesses'][kind]=dict(**d,file=str(save.relative_to(V)),sha256=filehash(save))
            seen.append(item);print(r['family'],r['task'],tr,list(item['witnesses']),flush=True)
            if len(seen)==r['lift_fail']:return seen
    raise AssertionError((r,len(seen)))

def main(pilot):
    assert filehash(V/'protocol/integer_recovery.md')==(V/'protocol/integer_recovery.sha256').read_text(encoding='utf-8-sig').split()[-1].lower()
    mode='recovery_pilot' if pilot else 'recovery_full';jobs=[]
    for tag in ('sweep_all','joint_public'):
        f=OUT/(tag+'.jsonl');sig=json.loads((OUT/(tag+'_done.json')).read_text());assert filehash(f)==sig.get('hash',sig.get('sha256'))
        jobs.extend(x for x in map(json.loads,f.read_text().splitlines()) if x['lift_fail'])
    assert sum(x['lift_fail'] for x in jobs)==19
    files={f:filehash(V/f)for f in ('protocol/integer_recovery.md','src/integer_recovery.py','tests/check_recovery.py','src/realize.py','src/sweep.py','cache/sweep.dll')};start=V/'protocol/recovery_start.json'
    if pilot:
        unit();jobs=jobs[:1]
        with start.open('x') as fp:json.dump(dict(files=files,at=datetime.datetime.now().astimezone().isoformat()),fp,indent=2)
    else:
        p=json.loads((OUT/'recovery_pilot_review.json').read_text());assert p['pass_all'] and p['fill']>=1 and files==json.loads(start.read_text())['files']
    rows=[]
    for r in jobs:rows.extend(work(r,mode))
    with (OUT/(mode+'.json')).open('x') as fp:json.dump(rows,fp,indent=2)
if __name__=='__main__':main(sys.argv[1]=='pilot')

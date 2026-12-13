"""Construct count witnesses or separating rational values using the public packet only."""
from kernels4 import *
import math

def dc(a,b,c):return F(2*c,a+b) if a+b else F(1)
def overlap(c):return c[1]+c[3]+c[5]+c[7],c[2]+c[3]+c[6]+c[7]
def dice_gap(base,y):
    a,b=overlap(base);i,j=overlap(y);t=sum(y);return dc(a,t,i)-dc(b,t,j)
def nominal(base):return dice_gap(base,[0]*4+base[4:])
def check_counts(c,y,h,o):
    return all(0<=a<=b for a,b in zip(y,c)) and (h<0 or sum(y)==h) and (o<0 or sum(y[4:])==o)
def parts(c,t):
    # Enumerate total overlap with A. For each, attainable overlap with B is an integer interval.
    neither,a,b,both=c
    for i in range(max(0,t-neither-b),min(a+both,t)+1):
        common0=max(0,i-a);common1=min(i,both);b0=max(0,t-i-neither);b1=min(b,t-i)
        yield (i,common0+b0,common1+b1,t,common0,b1)
def reconstruct(q,j):
    i,l,u,t,common0,b1=q;assert l<=j<=u;d=max(common0,j-b1);return [t-i-j+d,i-d,j-d,d]
def fixed(c,h,o,sgn,L,U):
    assert h>=0;nom=nominal(c)
    if h==0:
        y=[0]*8;v=(nom-dice_gap(c,y))*sgn*D;return y if L<=v<=U else None
    a,b=overlap(c);da=a+h;db=b+h;M=math.lcm(da,db,nom.denominator,D)
    low,high=(L*(M//D),U*(M//D)) if sgn>0 else (-U*(M//D),-L*(M//D))
    origin=int(nom*M);slope=2*(M//da);step=2*(M//db)
    if o>=0:outer=list(parts(c[:4],h-o));inner=list(parts(c[4:],o))
    else:outer=list(parts([x+y for x,y in zip(c[:4],c[4:])],h));inner=[(0,0,0,0,0,0)]
    for x in outer:
        for y in inner:
            origin2=origin-slope*(x[0]+y[0]);lo=max(x[1]+y[1],-((origin2-low)//step));hi=min(x[2]+y[2],(high-origin2)//step)
            if lo>hi:continue
            t=max(x[1],lo-y[2]);r=reconstruct(x,t)
            if o>=0:z=r+reconstruct(y,lo-t)
            else:
                outside=[min(u,v) for u,v in zip(r,c[:4])];z=outside+[u-v for u,v in zip(r,outside)]
            assert check_counts(c,z,h,o) and L<=sgn*(nom-dice_gap(c,z))*D<=U
            return z
    return None

def make_count(v,i,L,U):
    p=v['packet'];c=p['base'][i,0].tolist();h=int(p['area'][i,0]);o=int(p['overlap'][i,0]);sgn=v['sign'];a,b=overlap(c)
    sizes=[h] if h>=0 else list(dict.fromkeys([sum(c[4:]),a,b,(a+b)//2,a-c[3]-c[7],b-c[3]-c[7],0]))
    for t in sizes:
        z=fixed(c,t,o,sgn,L,U)
        if z is not None:return z,'fixed' if h>=0 else 'area_trial'
    if h<0:
        from realize import lift
        res=lift(v,i,L-1,U)
        if res is not None:return res[0][0].tolist(),'legacy_path'
    return None,'empty_fixed' if h>=0 else 'unresolved'

def unit():
    rng=random.Random(876541);count=hits=0
    for j in range(320):
        raw=[rng.randrange(8) for _ in range(rng.randrange(3,10))];c=[raw.count(i) for i in range(8)];sgn=rng.choice([-1,1]);h=rng.randrange(len(raw)+1);x=tuple(rng.sample(range(len(raw)),h));o=sum(raw[i]>=4 for i in x) if j%2 else -1
        feasible=set()
        for chosen in itertools.combinations(range(len(raw)),h):
            if o>=0 and sum(raw[i]>=4 for i in chosen)!=o:continue
            def gap(idx):
                pred=lambda bit:dc(sum(bool(v&bit) for v in raw),len(idx),sum(bool(raw[i]&bit) for i in idx))
                return pred(1)-pred(2)
            v=sgn*(gap([i for i,t in enumerate(raw) if t>=4])-gap(chosen));feasible.add(v)
        options=sorted(feasible);assert options
        for t in range(10):
            x=rng.choice(options);a=rng.randint(-10,10);b=rng.randint(-10,10);L=floor(x)+min(a,b);U=ceil(x)+max(a,b)
            z=fixed(c,h,o,sgn,L,U);ok=any(L<=w*D<=U for w in feasible);assert ok==(z is not None),(c,h,o,x,L,U)
            count+=1;hits+=int(ok)
    return dict(cases=320,queries=count,found=hits)

def inspect_task(src,old,group):
    f=V/src['source'];assert sha(f)==src['study']['filehash'];eye.cache_clear();v=unpack(f);assert v['packet']['base'].shape[1]==1;P0=pairs_for(v['visible']);ids=np.flatnonzero(~v['visible']);data=[]
    if len(ids):
        a,b=sides(v);c,d=sides(v,True)
        for j in range(0,len(P0),384):
            q=P0[j:j+384];L=a.query(q);U=b.query(q);lo=c.query(q);hi=d.query(q);mask=(L<INF)&(U>-INF);loose=(lo<INF)&(hi>-INF)
            assert np.array_equal(mask,loose) and np.array_equal(L<=U,lo<=hi+1)
            for r,t in np.argwhere(mask):
                v0,v1=map(int,q[r]);i=int(ids[t]);l,u,s,z=map(int,(L[r,t],U[r,t],lo[r,t],hi[r,t]));ed=bool((a.l[i]>=l and b.l[i]<=u) or (a.u[i]>=l and b.u[i]<=u))
                rec=dict(task=src['task'],tier=int(v['packet']['level']),drop=[v0,v1],add=i,L=l,U=u,outerL=s,outerU=z,endpoint=ed)
                if l>u:
                    assert s>z+1 and -INF<z<s<INF;mid=(s+z)//2;assert z<mid<s;rec.update(method='conflict',mid=mid)
                else:
                    counts,method=make_count(v,i,l,u);rec.update(method=method,counts=counts)
                data.append(rec)
    assert sum(r['L']<=r['U'] for r in data)==src['study']['strict'] and sum(r['endpoint'] for r in data)==src['study']['strict_ends']
    if old is not None:assert len(data)==old['strict']['separate']
    return data

def run(stage):
    confirm();assert sha(P/'witness_extension.md')==load(P/'witness_lock.json')['Hash'].lower();verify_core();lock('witness_code',[Path(__file__).resolve(),T/'tests/witness_check.py',P/'witness_lock.json',S/'src/realize.py']);awake();pilot=stage=='pilot';assert pilot or stage=='full';g='forus' if pilot else 'confirm';old={} if pilot else {z['name']:z for z in lines(O/'full_ablation.jsonl')}
    if pilot:save(O/'counts_unit.json',unit())
    else:assert load(O/'pilot_witness_check.json')['passed']
    rows=[z for z in lines(V/f'results/{g}_read.jsonl') if z['m']>z['b']];assert len(rows)==(3 if pilot else 50);out=O/f'{stage}_witness.jsonl';assert not out.exists();t=clock();n=0
    for row in rows:
        check(180);q=inspect_task(row,old.get(g+'-'+str(row['task'])),g);emit(out,dict(task=row['task'],source=row['source'],sha256=row['study']['filehash'],items=q));n+=len(q)
    print(stage,len(rows),n,round(clock()-t,2));save(out.with_suffix('.json'),dict(at=now(),tasks=len(rows),candidates=n,sha256=sha(out)))
if __name__=='__main__':run(sys.argv[1])

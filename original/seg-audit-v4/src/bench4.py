from kernels4 import *
from itertools import permutations
import psutil,platform,gc
COMBOS=[''.join(x) for x in permutations('ABC')]
CHUNK=384

def inventory(pilot):
    src={(z['family'],z['task']):z for z in lines(V/'results/timing_full.jsonl') if z['method']=='interval' and z['round']==0};assert len(src)==203
    old8={(z['family'],int(z['task'])) for z in readcsv(S/'results/speed_check.csv')};assert len(old8)==8
    data=[]
    def add(name,family,num,path,x):
        if pilot and (family,num) not in [('pilot',41),('ima',11),('forus',59)]:return
        assert path.exists() and sha(path)==x['filehash'],path
        row=dict(name=f'{family}-{num}',group=name,family=family,task=num,old8=int((family,num) in old8),source=path.relative_to(BASE).as_posix(),sha256=x['filehash'])
        for k in ('b','m','n','total','pairs','strict','strict_ends','outer','outer_ends'):row[k]=x[k]
        assert row['m']>row['b']>=2 and row['pairs']==row['m']*(row['m']-1)//2 and row['total']==row['pairs']*(row['n']-row['m'])
        data.append(row)
    for label in ['sweep_all','joint_public']:
        for x in lines(S/f'results/{label}.jsonl'):
            if (x['family'],x['task']) not in src:continue
            z=src[x['family'],x['task']];assert z['possible']==x['total']
            add('original' if label=='sweep_all' else 'transfer',x['family'],x['task'],BASE/z['source'],x)
    g='forus' if pilot else 'confirm'
    for z in lines(V/f'results/{g}_read.jsonl'):
        if z['m']>z['b']:add(g,g,z['task'],V/z['source'],z['study'])
    assert len(data)==len({r['name'] for r in data})==(3 if pilot else 253)
    return sorted(data,key=lambda x:x['name'])

def machine():
    p=psutil.Process();available=p.cpu_affinity();cpu=2 if 2 in available else available[0];p.cpu_affinity([cpu]);assert p.cpu_affinity()==[cpu];awake()
    return dict(at=now(),pid=p.pid,available=available,used=cpu,python=sys.version,platform=platform.platform(),cpu=os.environ['PROCESSOR_IDENTIFIER'],numpy=np.__version__,threads={k:os.environ[k] for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']},timer=time.get_clock_info('perf_counter').resolution)

def subset_of(v,x):
    m=x['pairs'];n=min(128,m)
    if x['old8'] or n==m:return np.arange(n)
    return np.sort(np.random.default_rng(seed(x['name'])).choice(m,n,replace=False))

def build(v,method):return tables(v) if method=='A' else sides(v)
def prep(v,idx,method):
    pairs=pairs_for(v['visible']);pairs=pairs if idx is None else pairs[idx];ids=np.flatnonzero(~v['visible'])
    return expand(pairs,ids) if method=='A' else pairs

def measure_side(k,obj,v,method,a):
    if method=='A':return matched_ref(obj,a,v['down' if k==0 else 'up'],k==0)
    return (cached(obj,a) if method=='B' else obj.query(a)).ravel()

def run_method(v,idx,method):
    # Fresh construction every time. Materialize identical flat C-order arrays for both sides.
    start=clock();tbl=build(v,method);t1=clock();p=prep(v,idx,method);t2=clock();slo=shi=0.;ys=[];n=len(p)
    step=n if idx is not None else CHUNK
    for j in range(0,n,step):
        z=p[j:j+step];ta=clock();L=measure_side(0,tbl[0],v,method,z);tb=clock();U=measure_side(1,tbl[1],v,method,z);tc=clock();slo+=tb-ta;shi+=tc-tb;ys.append((L,U))
    buf=ys[0] if len(ys)==1 else tuple(np.concatenate(z) for z in zip(*ys));end=clock()
    # Count logical array bytes per table (local arrays, before temporaries). Do not call this peak RSS.
    tablespace=sum(x.nbytes for obj in tbl for x in vars(obj).values() if isinstance(x,np.ndarray))
    return dict(total=end-start,build=t1-start,layout=t2-t1,kernel=end-t2,lo=slo,hi=shi,arrays_bytes=tablespace,query_bytes=p.nbytes,output_bytes=sum(w.nbytes for w in buf),prices=[len(obj.data) if method=='A' else obj.m for obj in tbl]),buf

def warmup(v):
    for m in 'ABC':
        t=build(v,m);p=pairs_for(v['visible'],2);data=expand(p,np.flatnonzero(~v['visible']))[:2] if m=='A' else p
        for side in (0,1):measure_side(side,t[side],v,m,data)

def compare(v,x,order,idx):
    records={};first=None
    for method in order:
        gc.disable()
        try:records[method],res=run_method(v,idx,method)
        finally:gc.enable()
        if first is None:first=res
        else:
            for j in [0,1]:assert np.array_equal(first[j],res[j]),(x['name'],method,j)
        del res
    L,U=first;ok=int((L<=U).sum());n=len(L);assert n==(x['total'] if idx is None else len(idx)*(x['n']-x['m']))
    if idx is None:assert ok==x['strict']
    return dict(order=order,times=records,hash=sha_out(L,U),num=n,kept=ok)

def calls(v,x,round0,slot):
    idx=subset_of(v,x);off=seed('order'+x['name']);order=COMBOS[(round0+off)%6];order2='BC' if (round0+off)%2 else 'CB'
    warmup(v);sample=compare(v,x,order,idx);full=compare(v,x,order2,None)
    return dict(round=round0,slot=slot,name=x['name'],sample_id=hashlib.sha256(idx.astype(np.int64)).hexdigest(),sample=sample,full=full)

def ablate(v,x):
    z={};P0=pairs_for(v['visible']);ids=np.flatnonzero(~v['visible']);primary=v['packet']['S'];checks=[]
    if len(ids):
        both=[sides(v,False),sides(v,True)];rng=np.random.default_rng(seed('spot'+x['name']));spots=set(rng.choice(x['total'],min(x['total'],6),replace=False).tolist());good=False
    tags=('strict','outer');keys=('total','lower','upper','separate','same','ends','inside_only','fixed','point')
    for label in tags:z[label]={k:0 for k in keys}
    if len(ids):
        for j in range(0,len(P0),CHUNK):
            q=P0[j:j+CHUNK];input_ok=[]
            for r,(a,b) in enumerate(both):
                L=a.query(q);U=b.query(q);ok=L<=U+r;lower=L<INF;upper=U>(-INF);sep=lower&upper
                start=(a.l[ids]>=L)&(b.l[ids]<=U);end=(a.u[ids]>=L)&(b.u[ids]<=U);ed=start|end
                assert not np.any(ed&~ok) and not np.any(ok&~sep)
                if r:
                    assert not np.any(inside&~ok) and not np.any(previous_end&~ed)
                    assert not np.any(inside&((L>low+1)|(U<high-1)))
                else:
                    inside=ok;previous_end=ed;low=L;high=U
                    if not good and ok.any():spots.add(j*len(ids)+int(ok.argmax()));good=True
                    for ix in sorted(spots):
                        at,col=divmod(ix,len(ids));at-=j
                        if not (0<=at<len(q)):continue
                        r0,r1=map(int,q[at]);i=int(ids[col]);l,u=interval_one(v,r0,r1,i)
                        lx=INF if l>=a.u[i] else max(l+1,int(a.l[i]));ux=-INF if u<b.l[i] else min(u,int(b.u[i]))
                        assert (lx,ux)==(L[at,col],U[at,col]),(x['name'],ix,lx,ux,L[at,col],U[at,col]);checks.append([r0,r1,i,lx,ux])
                row=z[tags[r]];row['total']+=L.size
                for key,mat in zip(keys[1:],[lower,upper,sep,ok,ed,ok&~ed,end&(~primary[q].any(1))[:,None],L==U]):row[key]+=int(mat.sum())
        assert len(checks)==len(spots)
    for tag in tags:
        r=z[tag];assert r['total']==x['total'] and r['same']==x[tag] and r['ends']==x[tag+'_ends'],(x['name'],tag,r,x)
    return dict(name=x['name'],**z,spots=checks)

def run(stage,round0):
    pilot=stage=='pilot';assert (pilot and round0==0) or (stage=='full' and 0<=round0<6)
    if not pilot:confirm()
    verify_core();lock('benchmark_code',[Path(__file__).resolve()]);env=machine();data=inventory(pilot);fn=O/f'{stage}_inventory.json'
    if not fn.exists():save(fn,data)
    else:assert load(fn)==data
    t0=clock();f=O/f'{stage}_timing_{round0}.jsonl';assert not f.exists();random.Random(SEED+round0).shuffle(data);save(O/f'{stage}_env_{round0}.json',env)
    for slot,x in enumerate(data):
        check(500);path=BASE/x['source'];eye.cache_clear();ts=clock();v=unpack(path);read=clock()-ts;W=v['visible'];assert v['n']==x['n'] and int(W.sum())==x['m'] and v['b']==x['b']
        if not round0:assert verify(path)['primary']==x['b']
        row=calls(v,x,round0,slot) if x['total'] else dict(round=round0,slot=slot,name=x['name'],skip='no insertion')
        row['parse_seconds']=read;emit(f,row)
        if not round0:emit(O/f'{stage}_ablation.jsonl',ablate(v,x))
        if pilot or (slot+1)%10==0 or slot+1==len(data):print(stage,round0,slot+1,x['name'],'elapsed_s',round(clock()-t0,2),now(),flush=True)
    assert len(lines(f))==len(data);save(f.with_suffix('.json'),dict(at=now(),n=len(data),seconds=clock()-t0,sha256=sha(f),passed=True))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))

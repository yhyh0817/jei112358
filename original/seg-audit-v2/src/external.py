"""One file at a time. A witness is a new, shorter packet for a compatible world."""
import csv,json,time,itertools,sys,hashlib,datetime
from rank_swap import *
from realize import lift,reconstruct
V=Path(os.environ['V2']);R=Path(os.environ['V1']);OUT=V/'results';DROOT=R/'results/witnesses/public_two';t=time.perf_counter
FIRST={'pilot':[41,47,50,56],'ima':[11,14,17,20]}
def filehash(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def index(pilot):
    with open(R/'results/tables/review_two_cases.csv',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            family=row['family'];j=int(row['task'])
            if family not in FIRST or (pilot and j not in FIRST[family]):continue
            yield family,DROOT/row['joint_packet']/(str(j)+'.npz')

def blocks(W,S,H,options):
    ids=np.flatnonzero(W);extra=ids[~S[ids]];initial=ids[S[ids]];chunk=[];n=0
    for group in (itertools.combinations(extra,2),itertools.product(extra,initial),itertools.combinations(initial,2)):
        for j,h in group:
            ok=H[options[j]&options[h]]
            if not len(ok):continue
            chunk.append(np.column_stack((np.full(len(ok),j),np.full(len(ok),h),ok)));n+=len(ok)
            if n>=480:
                yield np.ascontiguousarray(np.vstack(chunk),np.int32);chunk=[];n=0
        if chunk:yield np.ascontiguousarray(np.vstack(chunk),np.int32);chunk=[];n=0

def one(path,outdir):
    eye.cache_clear();tic=t();v=unpack(path);W=v['visible'];S=v['packet']['S'];orig=verify(path);b=v['b'];m=int(W.sum());n=len(W);assert b==orig['primary'] and orig['extra']==m-b
    z=dict(n=n,b=b,m=m,extra=m-b,input_sha256=filehash(path),level=int(v['packet']['level']),simple=int(m==b),fixed=0,endpoints=0,adaptive=0,interior=0,all_triples=m*(m-1)//2*(n-m),eligible=0,scanned=0,intervals=0,no_lift=0,complete=1,stop='base',attempts=0,witnesses={})
    bd,M,q=guard(v['down'],v['up'],v['s'],floor(v['cut']),ceil(v['cut']),W,b);assert b<=bd<=m;z.update(lower=bd,mandatory=M,overlap=q)
    if bd==m:z.update(status='proved',stop='lower',seconds=t()-tic);return z
    assert b>=2 and n>m
    lo,hi=tables(v);hidden,opt=lo.candidates(W);degree=opt.sum(0);z['eligible']=int((degree*(degree-1)//2).sum());assert z['eligible']<=z['all_triples']
    start=t();z['setup']=start-tic;stop='exhausted';z['first_endpoint']=None;z['first_adaptive']=None
    for batch in blocks(W,S,hidden,opt):
        if t()-start>=30 or z['scanned']>=2000000:stop='budget';break
        batch=batch[:2000000-z['scanned']];L=lo.thresholds(batch,True);z['scanned']+=len(batch);viable=L<v['down'][2,batch[:,2]]
        if not viable.any():continue
        batch=batch[viable];L=L[viable];U=hi.thresholds(batch);ii=batch[:,2]
        ok=(L<U)&(U>=v['up'][0,ii]);z['intervals']+=int(ok.sum());opt_lo=v['down'][0,ii];opt_hi=v['up'][2,ii]
        at_edge=ok&((opt_lo>L)|(opt_hi<=U));fixed=at_edge&(~S[batch[:,0]])&(~S[batch[:,1]])&(opt_hi<=U)
        def witness(kind,index,how):
            j,h,i=map(int,batch[index]);left,right=int(L[index]),int(U[index]);z['attempts']+=1
            vv=lift(v,i,left,right,how)
            if vv is None:z['no_lift']+=1;return False
            sub,loss,part=vv;dest=outdir/kind/path.name
            meta=reconstruct(v,(j,h,i),sub,kind,(left,right),dest)
            z['witnesses'][kind]=dict(**meta,kind=part,file=str(dest.relative_to(V)),sha256=filehash(dest));return True
        if fixed.any() and not z['fixed']:
            assert witness('fixed',int(np.flatnonzero(fixed)[0]),'ends');z['fixed']=1
        if at_edge.any() and not z['endpoints']:
            assert witness('endpoints',int(np.flatnonzero(at_edge)[0]),'ends');z['endpoints']=1;z['first_endpoint']=z['scanned']
        if not z['interior'] and not z['endpoints']:
            for ix in np.flatnonzero(ok&~at_edge):
                if t()-start>=30:stop='budget';break
                if witness('interior',int(ix),'inside'):z['interior']=1;break
        z['adaptive']=max(z['endpoints'],z['interior'])
        if z['adaptive'] and z['first_adaptive'] is None:z['first_adaptive']=z['scanned']
        if z['fixed'] and z['endpoints']:stop='all_success';break
        if z['endpoints'] and (S[batch[:,0]]|S[batch[:,1]]).all():stop='all_decided';break
        if stop=='budget':break
    z['complete']=int(stop=='exhausted');z['stop']=stop
    if z['complete']:assert z['scanned']==z['eligible']
    assert z['fixed']<=z['endpoints']<=z['adaptive'];z.update(status='counterexample' if z['adaptive'] else 'open',search=t()-start,seconds=t()-tic);return z

def run(pilot=True):
    for x in ('external_unit','rank_unit'):assert json.loads((OUT/(x+'.json')).read_text())['passed']
    for ln in (V/'protocol/external_freeze.sha256').read_text(encoding='utf-8-sig').splitlines()[1:]:
        h,f=ln.split('  ',1);assert filehash(f).upper()==h
    if not pilot:assert json.loads((OUT/'outside_pilot_done.json').read_text())['passed']
    tag='outside_pilot' if pilot else 'outside';start=t();allz=[]
    with open(OUT/(tag+'.jsonl'),'x',encoding='utf8') as fp:
        for family,path in index(pilot):
            assert time.time()<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()
            z=one(path,V/'packets'/tag/family);case=dict(family=family,task=int(path.stem),pilot=int(int(path.stem) in FIRST[family]),original=str(path.relative_to(R)),**z);allz.append(case)
            fp.write(json.dumps(case,ensure_ascii=False,default=lambda a:a.item())+'\n');fp.flush()
            print(len(allz),family,path.stem,z['status'],'b/m/lb',z['b'],z['m'],z['lower'],'tested',z['scanned'],'/',z['eligible'],'FEI',z['fixed'],z['endpoints'],z['interior'],z['stop'],round(z['seconds'],3))
    assert len(allz)==(8 if pilot else 150);counts=sum(x['status']!='open' and x['b']<x['m'] for x in allz)
    (OUT/(tag+'_done.json')).write_text(json.dumps(dict(passed=bool(counts),cases=len(allz),decided_extra=counts,seconds=t()-start,at=datetime.datetime.now().astimezone().isoformat()),indent=2));print('decided_extra',counts,'time',t()-start)
if __name__=='__main__':run(sys.argv[1]=='pilot')

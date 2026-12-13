"""Predefined cases and paired single-thread experiment, self-contained input hashes."""
from solver2 import *
from pilot import original,name
from certificate import sample_nom
from ima_eval import four_panel
from common import read
import csv,platform,collections
from ortools.linear_solver import pywraplp
OUT=V/'results';PACK=V/'packets'

def table(path,entries):
    assert entries
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in entries for k in r)));writer.writeheader();writer.writerows(entries)

def added(emit=False):
    _,rows,cols,x,names,readers,env=four_panel();mask=np.isfinite(x[:,:,0]);n=len(rows);ii=np.arange(n);panel=[];case=0;items=[]
    for seed in (94117,94123):
        o,q=sample_nom(mask,seed);assert q.min()>0
        for pair,(a,b) in enumerate(itertools.combinations(range(4),2)):
            d=x[:,:,a]-x[:,:,b];z=d[ii,o];sign=1 if z.sum()>0 else -1;T=abs(z.sum());g=sign*(z[:,None]-d);G,y=assignment(g,q,True);dual_bound(g,y,True)
            for tier,bottom in env(o,pair,sign).items():
                u=np.where(mask,sign*z[:,None]-bottom,np.nan);u[ii,o]=0.;assert np.nanmax(g-u)<1e-10
                U,yu=assignment(u,q,True);dual_bound(u,yu,True);assert U>G
                for screen,H in [('sign',T),('lead001',T+.001*n),('lead020',T+.02*n)]:
                    assert abs(G-H)>1.e-8
                    m=dict(family='new',case=case,tier=tier,screen=screen,n=n,slots=int(mask.sum()-n),pilot=0,seed=seed,a=names[a],b=names[b],pair=pair,sign=sign,counts='-'.join(map(str,q)))
                    panel.append(dict(**m,job=name(m),fully_known=G,threshold=H,unseen=U,possible=int(G>H)))
                    if G<H:items.append((m,np.nan_to_num(g,nan=-8.),np.nan_to_num(u,nan=-8.),o,H,120000))
                case+=1
    assert len(panel)==72 and len({name(m) for m,*_ in items})==len(items)
    if emit:table(OUT/'new_design.csv',panel)
    return items

def all_items(emit=False):
    items=[]
    for family,n in [('ima',38),('bsds',96),('riga',80)]:
        group=list(original(family));assert len(group)==n;items+=group
    items+=added(emit);assert len({name(m) for m,*_ in items})==len(items)
    if emit:
        rows=[dict(**m,job=name(m),threshold=H,limit=lim,input_hash=digest(g,u,o,H)) for m,g,u,o,H,lim in items];table(OUT/'inputs.csv',rows);print('cases',collections.Counter(r['family'] for r in rows),'hashes',len(set(r['input_hash'] for r in rows)))
        for m,g,u,o,H,lim in items:
            if m['family']=='new':
                assert digest(g,u,o,H) not in {r['input_hash'] for r in rows if r['family']!='new'}
    return items

def warmup():
    rng=np.random.default_rng(949);o=np.tile(np.arange(4),6);g=rng.uniform(-.05,.05,(len(o),4));u=g+rng.uniform(0,.04,g.shape);g[np.arange(len(o)),o]=u[np.arange(len(o)),o]=0
    H=sum(assignment(x,np.bincount(o),True)[0] for x in (g,u))/2;item=({},g,u,o,H,20000);a=[]
    for method in METHODS:
        z,w=checked(method,item);a.append(z['cost']);assert z['closed']
    q,y=via_scip(g,u,o,H,20000);assert q['closed'] and len(set(a+[q['cost']]))==1

def hashfile(file):
    with open(file,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def validate_protocol():
    for ln in (V/'protocol/freeze.sha256').read_text(encoding='utf-8-sig').splitlines()[1:]:
        raw,path=ln.split('  ',1);assert hashfile(path).upper()==raw
    for key in ('unit_small','pilot'):assert json.loads((OUT/f'{key}.json').read_text())['passed']

def prepare():
    validate_protocol();items=all_items(True);rng=np.random.default_rng(764103);schedule=[]
    for rep in range(3):
        for j in rng.permutation(len(items)):
            m,*_=items[j];order=list(METHODS)
            if rep==0 and m['family']=='new':order+=['SCIP']
            rng.shuffle(order);schedule.append(dict(rep=rep,index=int(j),job=name(m),order=order))
    pj(OUT/'schedule.json',schedule)
    files=list((V/'src').glob('*.*'))+[V/'tests/oracles.py',V/'build.ps1',V/'setup.ps1',V/'cache/audit2.dll',OUT/'inputs.csv',OUT/'new_design.csv',OUT/'schedule.json',OUT/'pilot.json',OUT/'unit_small.json']
    pj(V/'protocol/trial_start.json',dict(at=stamp(),versions=dict(python=sys.version,numpy=np.__version__,system=platform.platform(),scip=pywraplp.Solver.CreateSolver('SCIP').SolverVersion()),sha256={str(f.relative_to(V)):hashfile(f) for f in files}));return items,schedule

def execute():
    deadline();assert not (OUT/'trial.jsonl').exists();items,schedule=prepare();warmup();ts=NOW();hist=collections.Counter();ids={}
    with open(OUT/'trial.jsonl','x',encoding='utf8') as fp:
        for idx,step in enumerate(schedule):
            item=items[step['index']];m,g,u,o,H,lim=item;job=name(m);assert job==step['job'];hh=digest(g,u,o,H);rep=step['rep'];acc=[];other=None
            for pos,method in enumerate(step['order']):
                deadline();when=stamp()
                if method!='SCIP':
                    z,w=checked(method,item)
                    if z['closed']:acc.append(z['cost'])
                else:
                    z,w=via_scip(g,u,o,H,lim);z['margin']=direct_check(g,u,o,H,w['mask']);z['total']=z['seconds'];other=z
                assert digest(g,u,o,H)==hh
                key=f'{job}_{method}_{rep}';f=PACK/(key+'.npz');np.savez_compressed(f,**{k:w[k] for k in ('mask','lo','hi','price','tree') if k in w})
                r=dict(job=job,family=m['family'],case=m['case'],tier=m['tier'],screen=m['screen'],pilot=m['pilot'],rep=rep,idx=idx,pos=pos,method=method,start=when,hash=hh,packet=key,sha256=hashfile(f),**z)
                fp.write(json.dumps(r,ensure_ascii=False,default=lambda a:a.item())+'\n');fp.flush();hist[method]+=z['closed']
            assert len(set(acc))<=1,(job,acc)
            if acc:
                assert ids.setdefault(job,acc[0])==acc[0]
                if other:assert other['lower']<=acc[0]<=other['cost'],(job,other,acc)
            if idx%15==0 or idx+1==len(schedule):print(stamp(),idx+1,'/',len(schedule),'elapsed',round(NOW()-ts,1),'closed',dict(hist))
    pj(OUT/'trial_end.json',dict(at=stamp(),time=NOW()-ts,closed=hist,steps=len(schedule),sha256=hashfile(OUT/'trial.jsonl')))
if __name__=='__main__':
    with stayawake():execute()

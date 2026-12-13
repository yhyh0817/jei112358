"""Post-hoc comparison. Static pixel paths and a decision-only bisection oracle.
Counts only, no runtime comparison. Each world derives from one public file.
"""
from sweep import sides,pairs_for,OUT,V
from outside import F,D,unpack,verify,interval_one,floor,ceil,eye
from realize import move_path,ends,loss,reconstruct
from external import filehash,R
import sys,datetime,json,itertools,csv,math
import numpy as np
G=(2,3,5,9,17,33,65,129)

def sample(n,k):return {j*n//(k-1) for j in range(k)}

def feedback(n,judge):
    a,b=0,n
    for p in [a,b]:
        if judge(p)==0:return p
    for _ in range(15):
        if b-a<=1:break
        p=(a+b)//2;r=judge(p)
        if r==0:return p
        if r<0:a=p
        else:b=p
    return None

def validate_inputs():
    assert filehash(V/'protocol/grid.md')==(V/'protocol/grid.sha256').read_text(encoding='utf-8-sig').split()[-1].lower()
    for f in ('all_recheck','joint_public_checks','sweep_unit','external_unit'):
        assert json.loads((OUT/(f+'.json')).read_text())['passed']
    for tag,field in [('sweep_all','hash'),('joint_public','sha256')]:
        assert filehash(OUT/(tag+'.jsonl'))==json.loads((OUT/(tag+'_done.json')).read_text())[field]

def row(v0,tag,mode):
    j=v0['task'];f=v0['family'];path=R/v0['original'];assert filehash(path)==v0['filehash']
    r={'tag':tag,'family':f,'task':j,'pilot':v0['pilot'],'trials':v0['total'],'outer':v0['outer'],'endpoint':int(bool(v0['strict_ends'])),'interval':int(bool(v0['witnesses'])),'grid':None,'outer_grid':None,'feedback':0,'witnesses':{}}
    if r['endpoint']:
        w=v0['witnesses']['endpoints'];assert filehash(V/w['file'])==w['sha256'];assert verify(V/w['file'])['primary']==v0['b']
        r.update(grid=2,outer_grid=2,feedback=1);return r
    if not r['outer']:assert not r['interval'];return r
    assert not v0['outer_ends'];eye.cache_clear();v=unpack(path);assert verify(path)['primary']==v['b'];P=pairs_for(v['visible']);ids=np.flatnonzero(~v['visible']);assert len(P)*len(ids)==r['trials']
    A,B=sides(v,False);C,E=sides(v,True);cache={};winner={};check=possible=0
    def save(t,k,z):
        if t not in winner or k<winner[t][0]:winner[t]=(k,z)
    for pos in range(0,len(P),384):
        pairs=P[pos:pos+384];L=A.query(pairs);U=B.query(pairs);lo=C.query(pairs);hi=E.query(pairs)
        inside=L<=U;outer=lo<=hi+1;assert not np.any(inside&~outer);check+=int(inside.sum());possible+=int(outer.sum())
        for a,b in np.argwhere(outer):
            p,q=map(int,pairs[a]);i=int(ids[b]);d=int(L[a,b]);u=int(U[a,b]);dl=int(lo[a,b]);du=int(hi[a,b]);tr=(p,q,i)
            if i not in cache:
                gen,n=move_path(v,i,*ends(v,i));cache[i]=(gen,n,{})
            gen,n,known=cache[i]
            def point(k):
                if k not in known:
                    val=loss(v,i,gen(k));known[k]=(floor(val),ceil(val))
                return known[k]
            def judge(k):
                x,y=point(k)
                return -1 if x<d else 1 if y>u else 0
            def relaxed(k):
                x,y=point(k);return y>=dl and x<=du
            assert judge(0)<0 and judge(n)>0 and not relaxed(0) and not relaxed(n)
            found=feedback(n,judge)
            if found is not None:save('feedback',17,(tr,found,n,gen(found)))
            found_strict=found_loose=False
            for k in G:
                pts=sample(n,k);g=next((ix for ix in sorted(pts) if not judge(ix)),None);h=any(relaxed(ix) for ix in pts)
                assert (g is None or h) and (not found_loose or h) and (not found_strict or g is not None)
                if h and not found_loose:r['outer_grid']=min(k,r['outer_grid'] or k);found_loose=True
                if g is not None and not found_strict:save('grid',k,(tr,g,n,gen(g)));found_strict=True
    assert check==v0['strict'] and possible==v0['outer'];r['retested']=possible
    for method,(k,(tr,g,n,sub)) in winner.items():
        th=interval_one(v,*tr);file=V/'packets'/mode/f/method/(str(j)+'.npz');assert not file.exists()
        z=reconstruct(v,tr,sub,method,th,file);assert z['new_b']==v['b'] and z['new_total']==v0['m']-1
        r[method]=k if method=='grid' else 1;r['witnesses'][method]=dict(**z,step=g,length=n,file=str(file.relative_to(V)),sha256=filehash(file))
    return r

def main(pilot):
    validate_inputs();mode='grid_pilot' if pilot else 'grid_full';sig={f:filehash(V/f) for f in ('src/grid.py','protocol/grid.md','src/sweep.py','src/realize.py','cache/sweep.dll','tests/grid_check.py')}
    assert json.loads((OUT/'grid_unit.json').read_text())['passed'];freeze=V/'protocol/grid_start.json'
    if pilot:
        with freeze.open('x') as fp:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),files=sig),fp,indent=2)
    else:
        assert sig==json.loads(freeze.read_text())['files'];assert json.loads((OUT/'grid_pilot_review.json').read_text())['passed']
    out=OUT/(mode+'.jsonl');jobs=[]
    for tag in ['sweep_all','joint_public']:
        for s in (OUT/(tag+'.jsonl')).read_text().splitlines():
            r=json.loads(s)
            if r['m']==r['b'] or not r.get('closed',1):continue
            if pilot and (tag!='sweep_all' or not r['pilot']):continue
            jobs.append((r,tag))
    assert len(jobs)==(8 if pilot else 203)
    with out.open('x',encoding='utf-8') as fp:
        for ix,(x,tag) in enumerate(jobs):
            z=row(x,tag,mode);print(json.dumps(z),file=fp,flush=True)
            if 'retested' in z:print(ix+1,z['family'],z['task'],z['retested'],z['grid'],z['outer_grid'],z['feedback'],flush=True)
    (OUT/(mode+'_done.json')).write_text(json.dumps(dict(n=len(jobs),sha256=filehash(out)),indent=2))
if __name__=='__main__':main(sys.argv[1]=='pilot')

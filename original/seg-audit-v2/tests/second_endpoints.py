"""Another verifier for endpoint impossibility. Does not import either interval search implementation.
The U endpoint cannot help a primary, and the L endpoint cannot help a challenge.
Only deletion pairs still passing the untouched side have to be tested on the changed side.
"""
import numpy as np
from pathlib import Path
import sys,hashlib,importlib.util,time,json,itertools
from fractions import Fraction as F
V=Path(__file__).resolve().parents[1];R=V.parent/'seg-audit';OUT=V/'results'
spec=importlib.util.spec_from_file_location('geom',R/'tests/public_geometry.py');geom=importlib.util.module_from_spec(spec);spec.loader.exec_module(geom)

def reconstruct(path):
    with np.load(path,allow_pickle=False) as z:
        A,Y,s,S,a,h,delta=[z[k] for k in ['base','backup','s','S','area','overlap','margin_milli']]
    truth=[];geom.eye.cache_clear()
    for block,alt,area,inter in zip(A,Y,a,h):
        t=[geom.eye(tuple(w.tolist()),tuple(v.tolist()),int(e),int(f)) for w,v,e,f in zip(block,alt,area,inter)]
        truth.append([None if any(x is None for x in series) else sum(series)/len(t) for series in zip(*t)])
    nom=sum(w[0] for w in truth);H=abs(nom)+F(len(s)*int(delta),1000);rows=[]
    for x,a,c,g in truth:
        lo,hi=(x-c,x-a) if nom>0 else (a-x,c-x);obs=None if g is None else (x-g if nom>0 else g-x)
        rows.append((lo,lo if obs is None else obs,hi if obs is None else obs,hi))
    def grid(rnd):return np.array([[rnd(v) for v in a] for a in rows],np.int64).T
    return grid(geom.floor),grid(geom.ceil),geom.floor(H),geom.ceil(H),np.asarray(s,np.int64),Y[:,0,0]>=0,int(S.sum())

def prep(grid,s,k,H,challenge):
    l,lo,hi,u=grid;v=lo if challenge else hi;modified=l if challenge else u
    price=np.unique(np.r_[l*s,lo*s,hi*s,u*s,0]);w=price[:,None]*s;A=np.maximum(u-w,0);r=A-np.maximum(0,v-w);a=A-np.maximum(0,modified-w)
    need=A.sum(1)-H;order=np.argsort(-r,axis=1,kind='stable');seq=np.take_along_axis(r,order,axis=1);tot=seq[:,:k].sum(1);pivot=seq[:,k-1]
    # Single deletion screen. The exact other slot endpoint leaves this side unchanged.
    if challenge:allowed=(tot[:,None]+np.maximum(0,a-np.maximum(r,pivot[:,None]))<need[:,None]).all(0)
    else:allowed=(tot[:,None]-np.minimum(r,np.maximum(0,r-seq[:,k,None]))>=need[:,None]).any(0)
    alt=A-np.maximum(0,(u if challenge else l)-w)
    return (r,a,alt,need,k,order,seq,tot),allowed

def after_remove(data,P):
    # Subtract the two modified slots from the full ordered list, insert their new values.
    # Return top-k sum plus the marginal cutoff, space cost O(block * prices).
    r,a,_,need,k,order,seq,tot=data;low=max(0,k-2);hi=min(r.shape[1],k+3);idx=np.arange(len(need))[:,None]
    j,h=P.T;window=order[:,low:hi];left=seq[:,:low].sum(1)[:,None];q=np.zeros((len(need),len(P)),np.int8)
    # Replace deleted prefix slots with candidates from the boundary. Use a sorted temporary
    # list minus the removed members, independent of the C loop and price frontier.
    rest=[]
    for x in (j,h):
        was=(r[:,x]>seq[:,low,None]) | ((r[:,x]==seq[:,low,None]) & (x[None,:]<order[:,low,None]))
        q+=was;left=left-was*r[:,x];rest.append(a[:,x])
    for col in range(window.shape[1]):
        i=window[:,col,None];rest.append(np.where((j==i)|(h==i),-1,seq[:,low+col,None]))
    chunk=np.sort(np.stack(rest,axis=2),axis=2)[:,:,::-1];count=k-low+q
    sumk=left+np.take_along_axis(chunk.cumsum(2),(count-1)[:,:,None],axis=2)[:,:,0]
    kth=np.take_along_axis(chunk,(count-1)[:,:,None],axis=2)[:,:,0];nextk=np.take_along_axis(chunk,count[:,:,None],axis=2)[:,:,0];assert min(kth.min(),nextk.min())>=0
    return sumk,kth,nextk

def endpoint(data,other,pairs,ids,high):
    # The endpoint replacing i is held at its exact outward-rounded value.
    # Use direct savings increments and decrements at each price, without an insertion threshold.
    processed=0;survived=0;ok=0
    for left in range(0,len(pairs),112):
        P=pairs[left:left+112];processed+=len(P);score,_,_=after_remove(other,P);valid=(score>=other[3][:,None]).any(0)
        if not high:valid=~valid
        P=P[valid];survived+=len(P)
        if not len(P):continue
        score,kth,nextk=after_remove(data,P);r,a,alt,need=data[:4]
        for z in range(len(P)):
            if high:
                failed=np.flatnonzero(score[:,z]>=need)
                if not len(failed):ok+=len(ids);continue
                keep=np.ones(len(ids),bool)
                for p in failed[np.argsort(need[failed]-score[failed,z])]:
                    saving=np.maximum(0,r[p,ids]-np.maximum(alt[p,ids],nextk[p,z]));keep&=(score[p,z]-saving<need[p])
                    if not keep.any():break
                ok+=int(keep.sum())
            else:
                # i originally supplies no savings at the upper challenge input.
                gain=np.maximum(0,alt[:,ids]-kth[:,z,None]);ok+=int(((score[:,z,None]+gain)>=need[:,None]).any(0).sum())
    return dict(checked_pairs=processed,untouched_passed=survived,successful=ok)

def endpoints(path):
    down,up,hl,hu,s,W,b=reconstruct(path);J=np.flatnonzero(W);I=np.flatnonzero(~W);assert 2<=b<len(J)
    challenge,cl=prep(up,s,b-1,hl,True);primary,pr=prep(down,s,b,hu,False)
    def pairs(which):return np.array(list(itertools.combinations(J[which[J]],2)),np.int32).reshape(-1,2)
    left=endpoint(primary,challenge,pairs(cl),I,False);right=endpoint(challenge,primary,pairs(pr),I,True)
    return dict(left=left,right=right,full=len(J)*(len(J)-1)//2*len(I))

def run():
    output=[];ts=time.perf_counter()
    for group in ('sweep_all','transfer','matched'):
        f=OUT/(group+'.jsonl');data=[json.loads(q) for q in f.read_text().splitlines()];assert len(data)==dict(sweep_all=99,transfer=138,matched=150)[group]
        # Include positive controls, counting union of successes has no double count if no single deletion works.
        positives=0
        for q in data:
            if q['outer_ends']:
                if positives>=2:continue
                positives+=1
            elif 'interior' not in q['witnesses']:continue
            x=endpoints(R/q['original']);assert x['full']==q['total'];k=x['left']['successful']+x['right']['successful'];assert k==q['outer_ends'] if group=='sweep_all' else q['outer_ends']<=k<=2*q['outer_ends'],(q['family'],q['task'],k,q['outer_ends'])
            output.append(dict(group=group,family=q['family'],task=q['task'],endpoint_candidates=q['outer_ends'],**x));print(group,q['family'],q['task'],k,q['outer_ends'],round(time.perf_counter()-ts,1));(OUT/'second_endpoints.json').write_text(json.dumps(output,indent=2))
    (OUT/'second_endpoints_done.json').write_text(json.dumps(dict(passed=True,cases=len(output),seconds=time.perf_counter()-ts,zero=sum(q['endpoint_candidates']==0 for q in output)),indent=2))
if __name__=='__main__':run()


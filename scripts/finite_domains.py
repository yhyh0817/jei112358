"""Reconstruct finite pixel-grid local-coverage counts (Online Resource 1, Table S6). NumPy, no DLL or private files."""
import csv,json,itertools as it,math
from collections import Counter
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]/'results'
def csv_rows(name):
    with (R/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def domain(tag,N,area,h):
    A=(1<<area)-1
    masks=[sum(1<<i for i in inds) for inds in it.combinations(range(N),area)]
    assert len(masks)==math.comb(N,area)
    counts=csv_rows(tag+'_masks.csv');sizes=[]
    for i,d in enumerate(h):
        moved=(1<<d)-1;B=(A^moved)|(moved<<area)
        # Equal areas reduce the scaled Dice loss to an integer difference of overlaps.
        def loss(m):return d-(A&m).bit_count()+(B&m).bit_count()
        freq=Counter(map(loss,masks));assert sorted(freq)==list(range(2*d+1))
        archive={int(r['loss_units']):int(r['count']) for r in counts if int(r['row'])==i+1}
        assert freq==archive
        for r in counts:
            if int(r['row'])!=i+1:continue
            m=int(r['example'].replace('/','')[::-1],2);assert m.bit_count()==area and loss(m)==int(r['loss_units'])
        sizes.append(len(freq))
    return tuple(sizes)

def replay(tag,N,area,h):
    shape=domain(tag,N,area,h);axes=range(6);full=range(64)
    shown=[tuple(i for i in axes if x>>i&1) for x in full]
    unknown=[tuple(i for i in axes if i not in S) for S in shown]
    permitted=[S for S in shown if sum((1,-1)[i>=3] for i in S)==0];assert len(permitted)==20
    X=np.indices(shape,dtype=np.int16);safe=np.ones(shape,bool)
    for S in permitted:safe&=(sum(X[i] for i in S)*50<=50*sum(h)+6*area)
    # For each subset, explicitly group all worlds that agree on its observations.
    K=np.full(shape,7,np.int8)
    for x in full:np.minimum(K,len(shown[x]),where=safe.all(axis=unknown[x],keepdims=True),out=K)
    lower=[K.min(axis=a,keepdims=True) for a in unknown];upper=[K.max(axis=a,keepdims=True) for a in unknown]
    J=np.full(shape,7,np.int8)
    for x in full:np.minimum(J,len(shown[x]),where=(lower[x]==upper[x])&(upper[x]!=7),out=J)
    assert np.array_equal(safe,K!=7) and (J>=K).all()
    observed=Counter(zip(K.ravel().tolist(),J.ravel().tolist()));ref={(int(r['K']),int(r['J'])):int(r['worlds']) for r in csv_rows(tag+'_world_counts.csv')};assert observed==ref
    stats=Counter(worlds=int(K.size),masks_per_row=math.comb(N,area),legal=20,disclosures=64)
    for x,S in enumerate(shown):
        b=lower[x];m=len(S);fixed=(b==upper[x])&(b<=6)
        stats['public_states']+=int(b.size);stats['certified']+=int(fixed.sum())
        if not 3<=m<6:continue
        use=fixed&(b>=2)&(b<m);smaller=J.min(axis=unknown[x],keepdims=True)<m
        varies=J.min(axis=unknown[x],keepdims=True)!=J.max(axis=unknown[x],keepdims=True)
        local=np.zeros_like(use);ends=np.zeros_like(use)
        for j,k in it.combinations(S,2):
            for i in unknown[x]:
                y=x^(1<<j)^(1<<k)^(1<<i);ok=use&(lower[y]==b)&(upper[y]==b)
                stats['triples']+=int(use.sum());stats['values']+=int(use.sum())*shape[i];stats['accepted']+=int(ok.sum())
                local|=ok.any(axis=i,keepdims=True);ends|=ok.take([0,-1],axis=i).any(axis=i,keepdims=True)
        assert not np.any(local&~smaller)
        for key,cond in [('compared',use),('any_shorter',smaller),('ambiguous',varies),('local',local),('endpoints',ends),('only_interior',local&~ends),('local_misses',smaller&~local)]:stats[key]+=int((cond&use).sum())
    expected=json.loads((R/(tag+'_full.json')).read_text())
    for key,n in stats.items():assert expected[key]==n,(tag,key,n,expected[key])
    print('PASS',tag,dict(stats))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    replay('v4_pixel4x5',20,17,[2,2,3,3,3,0]);replay('v4_pixel',30,25,[3,3,4,4,4,0])

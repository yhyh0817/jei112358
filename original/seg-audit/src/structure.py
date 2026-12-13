"""Exact budget curves for multi-reader counterexample exclusion, by component and prices."""
import numpy as np, itertools, math, collections
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from certificate import proof_frontier

def split_blocks(nom,ok):
    # An item with >=2 surviving alternatives is indivisible, so form a clique on all its legal readers.
    n,r=ok.shape;ii,jj=np.where(ok);src=nom[ii];nc,lab=connected_components(csr_matrix((np.ones(len(src)),(src,jj)),shape=(r,r)),directed=True,connection='strong')
    possible=ok&(lab[None,:]==lab[nom,None]);gr=nx.Graph();lookup=collections.defaultdict(list)
    for i in range(n):
        allowed=np.flatnonzero(possible[i]);assert nom[i] in allowed
        for a,b in itertools.combinations(allowed,2):gr.add_edge(a,b);lookup[(a,b)].append(i)
    blocks=[];claimed=set()
    for es in nx.biconnected_component_edges(gr):
        links={tuple(sorted(uv)) for uv in es};rows=sorted(set(i for e in links for i in lookup[e]));cols=sorted(set(j for e in links for j in e));
        assert not claimed.intersection(rows);claimed.update(rows);blocks.append((np.array(rows),np.array(cols)))
    assert claimed==set(np.flatnonzero(possible.sum(1)>1))
    return blocks,possible

def prices(g,u):
    # Each independent intersection consists of a spanning tree of price differences.
    n,r=g.shape;ev=collections.defaultdict(set);edges=list(itertools.combinations(range(r),2));
    for a,b in edges:
        idx=np.where(np.isfinite(g[:,a]+g[:,b]))[0]
        for x,y in itertools.product((g,u),repeat=2):ev[a,b].update((x[idx,a]-y[idx,b]).tolist())
    for tree in itertools.combinations([e for e in edges if ev[e]],r-1):
        mat=np.zeros((r-1,r));
        for j,(a,b) in enumerate(tree):mat[j,a]=1;mat[j,b]=-1
        if np.linalg.matrix_rank(mat[:,:-1])<r-1:continue
        inv=np.rint(np.linalg.inv(mat[:,:-1]));series=[sorted(ev[a,b]) for a,b in tree];pools=itertools.product(*series)
        while True:
            subset=list(itertools.islice(pools,1024))
            if not subset:break
            yield np.column_stack([np.asarray(subset)@inv.T,np.zeros(len(subset))])

def curves_at(g,u,nom,P):
    n,r=g.shape;k=len(P);dp=np.zeros((k,1));affected=np.isfinite(g);affected[np.arange(n),nom]=False
    for i in range(n):
        ids=np.flatnonzero(affected[i]);diff=P[:,nom[i],None]-P[:,ids];after=np.maximum(0.,np.max(g[i,ids]+diff,axis=1));before=np.sort(u[i,ids]+diff,axis=1)[:,::-1];cost=np.maximum(after[:,None],np.column_stack([before,np.zeros(k)]))
        val=np.full((k,dp.shape[1]+len(ids)),np.inf)
        for b in range(len(ids)+1):np.minimum(val[:,b:b+dp.shape[1]],dp+cost[:,b,None],out=val[:,b:b+dp.shape[1]])
        dp=val
    return dp

def fixed_curve(g,u,nom):
    n,r=g.shape;assert np.all(np.isfinite(g).sum(1)>1)
    if r==2:
        a=np.arange(n);res=proof_frontier(g[a,1-nom],u[a,1-nom],1-2*nom);return res[0],2*n
    z=np.full(np.isfinite(g).sum()-n+1,np.inf);ct=0
    for p in prices(g,u):
        curve=curves_at(g,u,nom,p);ct+=len(p);z=np.minimum(z,curve.min(0))
    assert np.isfinite(z).all();return z,ct

def decompose(g,u,nom):
    mask=np.isfinite(g);blocks,legal=split_blocks(nom,mask);f=np.zeros(1);counts=[];valid=np.where(legal,g,np.nan);optim=np.where(legal,u,np.nan)
    for rows,cols in blocks:
        a=np.ix_(rows,cols);v,ct=fixed_curve(valid[a],optim[a],np.searchsorted(cols,nom[rows]));counts.append((len(rows),len(cols),ct));new=np.full(len(f)+len(v)-1,np.inf)
        for k,b in enumerate(v):new[k:k+len(f)]=np.minimum(new[k:k+len(f)],b+f)
        f=new
    return np.pad(f,(0,int(mask.sum()-legal.sum())),mode='edge'),counts,legal

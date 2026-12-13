"""Shared-reference certification. Scores are per item, rows are never dropped.
Assignment matrix has structural NaNs for missing labels. All functions use sums unless otherwise stated.
"""
import numpy as np,itertools,math
from scipy.optimize import linear_sum_assignment, milp, LinearConstraint, Bounds
from scipy import sparse
TOL=1e-10

def assignment(v,q,maximize=False):
    n,m=v.shape;q=np.asarray(q,int);assert np.all(q>=0) and q.sum()==n and len(q)==m
    col=np.repeat(np.arange(m),q)
    cost=(-v if maximize else v)[:,col];i,j=linear_sum_assignment(np.where(np.isnan(cost),np.inf,cost));ass=col[j]
    assert np.array_equal(i,np.arange(n)) and (np.bincount(ass,minlength=m)==q).all() and np.all(np.isfinite(v[i,ass]))
    return v[i,ass].sum(),ass

def sample_nom(mask,seed):
    r=np.random.default_rng(int(seed));nom=np.array([r.choice(np.flatnonzero(row)) for row in mask]);return nom,np.bincount(nom,minlength=mask.shape[1])

def endpoints(v,q):
    mi,a=assignment(v,q);ma,b=assignment(v,q,True)
    assert np.nanmin(v,1).sum()-1e-8<=mi<=ma+1e-8 and ma<=np.nanmax(v,1).sum()+1e-8
    return mi,ma,a,b

def dual_bound(v,ass,maximum=False):
    """Construct dual potentials from difference constraints; return gap in sum units."""
    a=(-v if maximum else v);n,m=a.shape;sel=a[np.arange(n),ass]
    edges=np.full((m,m),np.inf);ii,jj=np.where(np.isfinite(a));np.minimum.at(edges,(ass[ii],jj),a[ii,jj]-sel[ii]);p=np.zeros(m)
    for _ in range(m):p=np.minimum(p,(p[:,None]+edges).min(0))
    row=np.nanmin(a-p[None],axis=1);lower=row.sum()+p@np.bincount(ass,minlength=m);gap=sel.sum()-lower
    assert -1e-8<gap<1e-8,gap
    return gap,row,p

def spread(h,axis=-1):
    n=h.shape[axis];assert n%2==0
    return np.abs(h-np.median(h,axis=axis,keepdims=True)).sum(axis=axis)

def trim(h):
    """Full-panel, retained cases averaged, others assigned in equal numbers. Returns frontier by even count."""
    h=np.asarray(h);n=len(h);assert n%2==0
    order=np.argsort(h,kind='stable');z=h[order];c=np.r_[0,np.cumsum(z)];rows=[]
    for b in range(0,n+1,2):
        size=n-b;k=size//2;lo=np.arange(b+1);d=c[lo+size]-2*c[lo+k]+c[lo];j=int(d.argmin());rows.append((max(0.,d[j]),np.r_[order[:j],order[j+size:]]))
    return rows

def joint_retention(h,b,weight=None,time_limit=45):
    """Minimize max unnormalized half-width across columns by retaining b rows, an even number."""
    n,p=h.shape;assert (n-b)%2==0;weight=np.ones(p) if weight is None else np.asarray(weight)
    # x[0:n]=retain, t medians, d absolute deviations on remaining rows, R max weighted total
    scale=1000.;a=h*scale;mi=a.min(0);ma=a.max(0);ix=np.arange(n*p).reshape(n,p)+n+p;L=n+p+n*p+1
    lower=np.r_[np.zeros(n),mi,np.zeros(n*p+1)];upper=np.r_[np.ones(n),ma,np.full(n*p+1,np.inf)]
    rr=[];cc=[];vv=[];lb=[];ub=[]
    def add(j,v,l=-np.inf,u=np.inf):
        rr.extend([len(lb)]*len(j));cc.extend(j);vv.extend(v);lb.append(l);ub.append(u)
    add(list(range(n)),[1]*n,b,b)
    for j in range(p):
        for i in range(n):
            add([i,n+j,ix[i,j]],[a[i,j]-mi[j],1,1],a[i,j]);add([i,n+j,ix[i,j]],[ma[j]-a[i,j],-1,1],-a[i,j])
        add(list(ix[:,j])+[L-1],[weight[j]]*n+[-1],u=0.)
    mat=sparse.coo_matrix((vv,(rr,cc)),shape=(len(lb),L)).tocsc()
    res=milp(np.r_[np.zeros(L-1),1.],integrality=np.r_[np.ones(n),np.zeros(L-n)],bounds=Bounds(lower,upper),constraints=LinearConstraint(mat,lb,ub),options={'time_limit':time_limit,'mip_rel_gap':1e-8})
    assert res.x is not None,res.message
    retain=res.x[:n]>.5;assert retain.sum()==b
    val=0. if b==n else max(spread(h[~retain],axis=0)*weight)
    assert abs(val-res.fun/scale)<1e-6 or res.status!=0
    return val,np.flatnonzero(retain),res.mip_dual_bound/scale,res.mip_gap,res.status

def exchange(g,s,idx=False):
    """s=+1 for switches 0->1 and -1 for 1->0. g can be negative. No switch is feasible."""
    a=np.flatnonzero(s==1);b=np.flatnonzero(s==-1);k=min(len(a),len(b))
    a=a[np.argsort(-g[a],kind='stable')[:k]];b=b[np.argsort(-g[b],kind='stable')[:k]];gain=g[a]+g[b];k=int((gain>0).sum());v=gain[:k].sum()
    return (v,a[:k],b[:k]) if idx else v

def loss_fast(g,s):
    h=g*s;n0=int(np.count_nonzero(s>0))
    if n0==0 or n0==len(g):return 0.
    t=np.partition(h,n0)[n0];return np.maximum(g-s*t,0).sum()

def min_flip(g,s,target):
    _,a,b=exchange(g,s,True);v=np.cumsum(g[a]+g[b]);k=np.searchsorted(v,target,side='right')+1
    if k>len(v):return None
    return np.stack((a[:k],b[:k]),axis=1).ravel()

def proof_frontier(g,u,s):
    """Returns exact minimum post-revelation worst losses, knots, and queried index orders."""
    assert (g<=u+1e-9).all() and np.isin(s,[-1,1]).all();n=len(g);ts=np.unique(np.r_[g*s,u*s]);z=s*ts[:,None]
    init=np.maximum(u-z,0);drop=init-np.maximum(g-z,0);order=np.argsort(-drop,axis=1,kind='stable');saved=np.take_along_axis(drop,order,axis=1).cumsum(1)
    values=init.sum(1,keepdims=True)-np.column_stack([np.zeros(len(ts)),saved]);ii=values.argmin(0);best=values[ii,np.arange(n+1)]
    assert np.all(np.diff(best)<1e-8) and abs(best[-1]-exchange(g,s))<1e-8
    return np.maximum(best,0),ts[ii],order[ii]

def proof_min(g,u,s,target):
    best,t,order=proof_frontier(g,u,s);ok=np.flatnonzero(best<=target)
    if not len(ok):return None
    k=int(ok[0]);idx=order[k,:k];upper=u.copy();upper[idx]=g[idx];assert exchange(upper,s)<=target+1e-8
    return idx,t[k],best[k]

def proof_multi(g,u,nom,target,subset=None,time_limit=40):
    """Offline minimum number of additional *edges* for a no-flip proof; finite edges only.
    Equivalent sparse index dual. Potentials include nominal edges and fit any load vector generated by nom.
    Payments attach to individual alternate annotations, unless a common row group is passed.
    """
    n,r=g.shape;assert np.array_equal(np.isfinite(g),np.isfinite(u));assert np.nanmax(g-u)<1e-8
    i,j=np.where(np.isfinite(g));m=len(i);active=j!=nom[i];group=np.arange(m) if subset is None else np.asarray(subset)[i,j]
    unique,z=np.unique(group[active],return_inverse=True);k=len(unique);width=k+r+n
    # d_i >= g_ij + price_nom_i - price_j, after revealing a slot
    rows=np.arange(m);matrix=sparse.coo_matrix((np.r_[(u[i,j]-g[i,j])[active],np.ones(m),-np.ones(m),np.ones(m)],(np.r_[rows[active],rows,rows,rows],np.r_[z,k+j,k+nom[i],k+r+i])),shape=(m,width)).tocsc()
    mat=sparse.vstack([matrix,sparse.csr_matrix(np.r_[np.zeros(k+r),np.ones(n)][None])],format='csc')
    lb=np.r_[np.zeros(k),np.full(r,-np.inf),np.zeros(n)];ub=np.r_[np.ones(k),np.full(r+n,np.inf)];lb[k]=ub[k]=0
    scaling=1000.
    res=milp(np.r_[np.ones(k),np.zeros(r+n)],integrality=np.r_[np.ones(k),np.zeros(r+n)],bounds=Bounds(lb,ub),constraints=LinearConstraint(mat*scaling,np.r_[u[i,j]*scaling,-np.inf],np.r_[np.full(m,np.inf),target*scaling]),options={'time_limit':time_limit,'mip_rel_gap':1e-8})
    if res.x is None:return None,res
    chosen=res.x[:k]>.5;reveal=np.zeros_like(g,bool);reveal[i[active],j[active]]=chosen[z];upper=np.where(reveal,g,u);q=np.bincount(nom,minlength=r)
    worst,_=assignment(upper,q,True);assert worst<=target+2e-7,(worst,target)
    return (reveal,worst),res

def flip_multi(g,nom,target,time_limit=40,eps=1e-7):
    """Minimum changed rows to exceed target by at least eps (sum units)."""
    n,r=g.shape;i,j=np.where(np.isfinite(g));m=len(i);e=np.arange(m);c=(j!=nom[i]).astype(float)
    b=np.r_[np.ones(n),np.bincount(nom,minlength=r)];mat=sparse.coo_matrix((np.r_[np.ones(2*m),g[i,j]*1000],(np.r_[i,n+j,np.full(m,n+r)],np.tile(e,3))),shape=(n+r+1,m)).tocsc()
    res=milp(c,integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(mat,np.r_[b,(target+eps)*1000],np.r_[b,np.inf]),options={'time_limit':time_limit,'mip_rel_gap':1e-8})
    if res.x is None:return None,res
    pick=res.x>.5;a=j[pick];assert (i[pick]==np.arange(n)).all() and np.array_equal(np.bincount(a,minlength=r),b[n:]);assert g[np.arange(n),a].sum()>target
    return a,res

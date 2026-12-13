"""Two types of positive certificates. No unknown label enters a policy's choice."""
import numpy as np
import heapq

def path(l,g,k,order,steps=None,trace=False):
    """Exact max-gain curve for k selected items on one side, from zero to k reveals."""
    base=float(l[order[:k]].sum())
    if steps is None:steps=k
    if steps==0:return (order[:k],np.empty(0,int)) if trace else (base,[])
    free=set(order[:k]);paid=[];rest=order[k:]
    direct=[(l[i]-g[i],i) for i in free];small=[(l[i],i) for i in free];other=[(-g[i],i) for i in rest]
    for h in (direct,small,other):heapq.heapify(h)
    deltas=[]
    for _ in range(steps):
        while direct[0][1] not in free:heapq.heappop(direct)
        while small[0][1] not in free:heapq.heappop(small)
        if not other or direct[0][0]<=small[0][0]+other[0][0]:
            cost,i=heapq.heappop(direct);free.remove(i);paid.append(i)
        else:
            a,i=heapq.heappop(small);b,j=heapq.heappop(other);cost=a+b;free.remove(i);paid.append(j);heapq.heappush(other,(-g[i],i))
        deltas.append(-cost)
    if trace:return np.array(sorted(free),int),np.array(paid,int)
    return base,deltas

def signs(g,l,s,targets=None):
    """Maximize guaranteed gain after up to b revelations. Works for unbalanced nominal loads.

    If targets are given, only evaluate k capable of beating one of them, and recover
    the shortest witness for each. Never require side information for online choices.
    """
    assert np.all(l<=g+1e-10) and np.isin(s,[1,-1]).all()
    n=len(s);indices=[np.flatnonzero(s==z) for z in (1,-1)];K=min(map(len,indices));order=[a[np.argsort(-l[a],kind='stable')].tolist() for a in indices]
    allcurve=targets is None
    if allcurve:curve=np.zeros(n+1)
    else:
        targets=np.asarray(targets);assert (targets>=0).all();best=np.full(len(targets),n+1,int);which=[None]*len(best)
        opt=np.cumsum(sum(np.sort(g[a])[::-1][:K] for a in indices));base=np.cumsum(sum(l[o][:K] for o in order))
        can=opt>targets.min()-1e-10
        for j,x in enumerate(targets):
            m=np.flatnonzero(base>x)
            if len(m):best[j]=0;which[j]=(m[0]+1,0,0)
    for k in range(1,K+1):
        if not allcurve:
            if not can[k-1]:continue
            if not ((best>0)&(opt[k-1]>targets-1e-10)).any():continue
            lim=min(k,max(best)-1)
        else:lim=k
        x,u=path(l,g,k,order[0],lim);y,v=path(l,g,k,order[1],lim)
        gains=np.r_[u,v];ranking=np.argsort(-gains,kind='stable');z=np.r_[x+y,x+y+np.cumsum(gains[ranking])]
        if allcurve:
            curve[:len(z)]=np.maximum(curve[:len(z)],z);curve[len(z):]=np.maximum(curve[len(z):],z[-1]);continue
        costs=np.searchsorted(z,targets,side='right')
        for j,cost in enumerate(costs):
            if cost<len(z) and cost<best[j]:
                first=int(np.count_nonzero(ranking[:cost]<lim));best[j]=cost;which[j]=(k,first,cost-first)
    if allcurve:return curve
    solutions=[]
    for j,key in enumerate(which):
        if key is None:solutions.append(None);continue
        k,p,q=key;f1,a=path(l,g,k,order[0],p,True);f2,b=path(l,g,k,order[1],q,True);free=np.r_[f1,f2];paid=np.r_[a,b];switch=np.r_[free,paid];gain=l[free].sum()+g[paid].sum()
        assert len(np.unique(switch))==2*k and s[switch].sum()==0 and len(paid)==best[j] and gain>targets[j]-1e-10
        solutions.append((paid,switch,gain))
    return solutions

"""Independent finite oracles. No calls to the search to define a correct answer."""
from solver2 import *
from verify_boxes import matrix
from collections import Counter
from itertools import product,permutations

def rows_test():
    rng=np.random.default_rng(341204);stats=Counter();stats['min_d']=1;stats['max_d']=10
    for d in range(1,11):
        subs=np.arange(2**d,dtype=np.int32);pay=(subs[:,None]>>np.arange(d))&1;k=pay.sum(1)
        for _ in range(130):
            g=rng.integers(-4,5,d+1);u=g+rng.integers(0,6,d+1);a=int(rng.integers(d+1));g[a]=u[a]=0;ids=np.delete(np.arange(d+1),a)
            c=rng.integers(-3,4,d+1);p=c+rng.integers(-4,5,d+1)
            v=np.tile(u,(len(subs),1));v[:,ids]=np.where(pay,g[ids],u[ids]);col=(v-c).argmax(1)
            z=v[subs,col]-p[col]+p[a];full=np.full(d+1,10000);np.minimum.at(full,k,z)
            b=int((g-c).argmax());hi=sorted([j for j in ids if (u[j]-c[j],-j)>(g[b]-c[b],-b)],key=lambda j:(c[j]-u[j],j))
            tab=np.full(d+1,10000);pairs=set()
            for r,j in enumerate(hi):
                tab[r:d]=np.minimum(tab[r:d],u[j]-p[j]+p[a]);pairs.update((j,u[j],h) for h in range(r,d))
            tab[len(hi):]=np.minimum(tab[len(hi):],g[b]-p[b]+p[a]);pairs.update((b,g[b],h) for h in range(len(hi),d+1))
            assert set(zip(col,v[subs,col],k))==pairs and np.array_equal(full,tab)
            stats['general_rows']+=1;stats['subsets']+=len(subs)
    for h in range(540):
        n=1+h%23;o=rng.integers(0,4,n,dtype=np.int32);ii=np.arange(n);g=rng.integers(-8,9,(n,4))/8;u=g+rng.integers(0,8,(n,4))/8
        missing=rng.random((n,4))<.28;g[missing]=u[missing]=-8;g[ii,o]=u[ii,o]=0
        l=rng.integers(-16,10,4)/8;hi=l+rng.integers(0,19,4)/8;l[0]=hi[0]=0;lam=float(rng.integers(0,12)/8);b=int(rng.integers(0,3*n+1))
        v=matrix(g,u,o);out=np.zeros((8,n,4));z=np.zeros(8);stable=lib.v2_unit(n,v,o,l,hi,b,lam,out,z);assert 0<=stable<=n
        j=(v-(l+hi)*.5).argmax(2);cost=np.take_along_axis(v,j[:,:,None],2)[:,:,0]
        for k in range(8):
            p=np.array([0.,*[hi[t] if k&(1<<(t-1)) else l[t] for t in range(1,4)]])
            support=cost-p[j]+p[o,None];f=np.stack([support[:,box.POP==i].min(1) for i in range(4)],1)
            assert np.array_equal(f,out[k]);assert np.array_equal(np.minimum.accumulate(f,1),np.minimum.accumulate(out[k],1))
            assert (f+lam*np.arange(4)).min(1).sum()-lam*b==z[k];stats['exact_entries']+=4*n;stats['multipliers']+=1
        stats['four_rows']+=n;stats['stable']+=stable
    return dict(stats)

def synthetic(seed):
    rng=np.random.default_rng(450697+seed);n=4+(seed%3);o=np.arange(n)%4;rng.shuffle(o);ii=np.arange(n)
    g=rng.integers(-30,30,(n,4))/128.;u=g+rng.integers(1,50,(n,4))/128.
    if n>4:
        for i in range(n):
            k=rng.choice(np.delete(np.arange(4),o[i]),1 if n==5 else 1+int(i%3==0),replace=False);g[i,k]=u[i,k]=-8.
    g[ii,o]=u[ii,o]=0;A=np.array(sorted(set(permutations(o))));A=A[(g[ii,A]!=-8).all(1)]
    full=g[ii,A].sum(1).max();unknown=u[ii,A].sum(1).max();H=(np.floor((full+(unknown-full)*rng.uniform(.02,.98))*128)+.375)/128
    return (dict(n=n,seed=seed),g,u,o,H,120000),A

def oracle(item,A):
    _,g,u,o,H,_=item;ii=np.arange(len(o));mask=(g!=-8);mask[ii,o]=False;i,j=np.where(mask);m=len(i)
    # Each assignment is evaluated directly for all payment patterns in one matrix operation.
    delta=(A[:,i]==j)*(g[i,j]-u[i,j]);start=u[ii,A].sum(1);pay=(np.arange(1<<m)[:,None]>>np.arange(m))&1
    score=(pay@delta.T+start).max(1);opt=pay.sum(1)[score<=H].min();return int(opt),len(A),len(pay)

def small():
    stats=Counter();costs=[]
    for seed in range(120):
        item,A=synthetic(seed);correct,na,npay=oracle(item,A);stats['assignments']+=na;stats['payments']+=npay;stats['joint_comparisons']+=npay*na
        for method in METHODS:
            z,w=checked(method,item);assert z['closed'] and z['cost']==correct,(seed,method,correct,z);stats['trees']+=1;stats['corners']+=int(z['corners'])
        costs.append(correct);stats['cases']+=1
    return dict(stats,fee_histogram=dict(Counter(costs)))
if __name__=='__main__':
    ts=NOW();r=rows_test();print('rows',r);pj(V/'results/unit_rows.json',r);s=small();print('brute',s);pj(V/'results/unit_small.json',dict(**s,passed=True,at=stamp(),seconds=NOW()-ts))

"""D4. Independent finite masks, exact identities and exhaustive feedback comparison."""
from fractions import Fraction as F
from itertools import permutations
from common import dump
from geometry import envelope
import numpy as np, time

def example(m):
    d=3*(m+1);N=200*d
    def D(x,y):return F(2*min(x,y),x+y)
    def gap(t):return D(N+d,t)-D(N,t)
    e=gap(N+1)-gap(N);delta=F(d,2*N+d)
    assert e==F(2*(N+d),(2*N+d+1)*(2*N+d))+F(1,2*N+1)
    assert 0<e<F(2,N) and m*e<2*delta and (m+1)*gap(N+1)-m*gap(N+1)-gap(N)==e
    assert gap(N+1)-gap(N+d)==e-2*delta and 1-delta==F(400,401)
    assert abs(envelope(N,N+d,N)-float(delta))<1e-12
    if m<=64:
        A=np.arange(N+d)<N+d;B=np.arange(N+d)<N;R=np.arange(N+d)<N+1
        def score(x,y):return F(2*int((x&y).sum()),int(x.sum()+y.sum()))
        assert min(score(x,y) for x in (A,B,R) for y in (A,B,R))==1-delta
        assert score(A,R)-score(B,R)==gap(N+1)
        for t in range(0,2*N+1):
            # For t>N, at least t-N of G is outside B. A free background of N pixels is allowed.
            assert 2*min(t,N)*d*(2*N+d) <= d*(N+t)*(N+d+t)
    return e,2*delta

def main():
    t=time.perf_counter();ns=list(range(2,65))+[399,400,401,1000,10**5,10**6];evalues={m:example(m) for m in ns};cases=checks=products=0
    for r in [2,3,4]:
        arcs=list(permutations(range(r),2));L=len(arcs);idx=np.arange(1<<L);bits=(idx[:,None]>>np.arange(L))&1;inc=np.zeros((L,r),int)
        for j,(a,b) in enumerate(arcs):inc[j,a]=1;inc[j,b]=-1
        cy=idx[np.all((bits@inc)==0,1)];dag=np.zeros(len(idx),bool)
        for order in permutations(range(r)):
            pos=np.argsort(order);allow=sum(1<<j for j,(a,b) in enumerate(arcs) if pos[a]<pos[b]);dag|=(idx&allow)==idx
        for graph in idx:
            m=graph.bit_count()
            if m<2:continue
            e,d2=evalues[m];ratio=d2/e;sub=idx[(idx&graph)==idx];moves=cy[(cy&graph)==cy];sz=bits[moves].sum(1);paid=bits[sub]@bits[moves].T
            assert ratio.numerator*L<2**63-1
            maximum=np.max(sz[None]*ratio.denominator-paid*ratio.numerator,axis=1)
            assert np.array_equal(maximum<=ratio.denominator,dag[sub^graph]);cases+=1;checks+=len(sub);products+=len(sub)*len(moves)
    info=dict(status='PASS',sizes=ns,graphs=cases,subsets=checks,legal_move_tests=products,min_pair_dice=400/401,seconds=time.perf_counter()-t)
    dump('results/tables/nested_tests.json',info);print(info)
if __name__=='__main__':main()

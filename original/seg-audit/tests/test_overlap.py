from fractions import Fraction as F
from common import dump
from geometry import envelope
import numpy as np
from itertools import permutations
from pathlib import Path

def valid(m):
    d=m+1;N=200*d;X=set(range(N-d));P=set(range(N-d,N));Q=set(range(N,N+d));R=set(range(N+d,N+2*d))
    a=X|P;b=X|Q;r=X|set(sorted(Q)[1:])|{min(R)};r2=X|set(sorted(P)[1:])|{min(R)};r3=X|{min(P)}|set(sorted(R)[1:]);
    def dice(x,y):return F(2*len(x&y),len(x)+len(y))
    def gap(x):return dice(a,x)-dice(b,x)
    allm=[a,b,r,r2,r3];assert all(len(z)==N for z in allm);worst=min(dice(x,y) for x in allm for y in allm);assert worst>=F(199,200)
    assert m*(gap(r)+gap(r2))+gap(r3)==F(1,N) and gap(r)-gap(b)==F(1,N) and gap(r)-gap(a)==F(1-2*d,N)
    a=set(range(N));b=set(range(N,2*N));r=b|{2*N};alt=set(range(m))|set(range(N+m,2*N));r2=a|{2*N};r3={0}|set(range(2*N,5*N+1));e=F(1,2*N+1)
    assert dice(r,alt)>F(99,100) and gap(r)-gap(alt)==e-F(2*m,N) and m*(gap(r)+gap(r2))+gap(r3)==e and gap(r)-gap(b)==e
    assert m*e-2*F(m,N)<0 and envelope(N,N,0)==1.
    return float(worst),float(dice(r,alt))

def graphs():
    pairs=[valid(m)for m in range(2,65)];tot=0;cnt=0;graphs=0
    for r in [2,3,4]:
        arcs=list(permutations(range(r),2));L=len(arcs);idx=np.arange(1<<L);bits=(idx[:,None]>>np.arange(L))&1;inc=np.zeros((L,r),int)
        for j,(a,b) in enumerate(arcs):inc[j,a]=1;inc[j,b]=-1
        validcy=idx[np.all((bits@inc)==0,1)];acyclic=np.zeros(len(idx),bool)
        for order in permutations(range(r)):
            key=np.argsort(order);allow=sum(1<<j for j,(a,b) in enumerate(arcs) if key[a]<key[b]);acyclic|=(idx&allow)==idx
        for graph in idx:
            m=graph.bit_count()
            if m<2:continue
            d=m+1;N=200*d;sub=idx[(idx&graph)==idx];cy=validcy[(validcy&graph)==validcy];sz=bits[cy].sum(1);revealed=bits[sub]@bits[cy].T
            assert np.array_equal(np.max(sz[None]-revealed*2*d,axis=1)<=1,acyclic[sub^graph])
            assert np.array_equal(np.max(N*sz[None]-revealed*(2*m*(2*N+1)),axis=1)<=N,acyclic[sub^graph]);cnt+=len(sub);tot+=len(sub)*len(cy);graphs+=1
    stats=dict(constructed_sizes=len(pairs),min_fixed_dice=min(x[0]for x in pairs),min_free_reader_dice=min(x[1]for x in pairs),graphs_per_variant=graphs,patterns_per_variant=cnt,products_per_variant=tot,verdict='PASS');print(stats);dump('results/tables/high_overlap_tests.json',stats)
if __name__=='__main__':graphs()

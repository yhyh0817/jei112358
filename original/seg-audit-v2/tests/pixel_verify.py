"""Read-only from archive. Exact, no model, optimizer, V1 or V2 imports."""
from pathlib import Path
from itertools import combinations
from fractions import Fraction as F
import numpy as np
import json
D=Path(__file__).resolve().parents[1]/'results'

def main():
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    with np.load(D/'pixel_worlds.npz',allow_pickle=False) as z:pack=dict(z)
    v=int(pack['area']);w=int(pack['pixel_width']);assert v==24500 and w==175
    def bits(name):return np.unpackbits(pack[name],axis=-1,count=w).astype(bool)
    A=bits('A');B=bits('B');assert A.shape==(141,w) and int(A.sum())==v and np.all(B.sum((1,2))==v)
    # With both masks of size v, Dice is intersection/v. All six switches
    # are jointly permitted. Every individual loss is >=0, so all switches
    # maximize loss. The exact attainable endpoints follow by using A or B.
    h=v-(A&B).sum((1,2));assert list(h)==[123,123,165,165,171,0]
    s=list(pack['s']);assert sum(s)==0 and len(list(filter(lambda T:sum(s[i] for i in T)==0, (t for k in range(7) for t in combinations(range(6),k)))))==20
    goal=int(2*h.sum()-pack['threshold']);assert goal==600 and F(int(pack['threshold']-h.sum()),6*v)==F(1,1000)
    # For each packet compute the best and worst attainable minimum number
    # by sorting directly. The endpoint choices here are simultaneous per image.
    def K(z):
        for k,t in enumerate(np.cumsum(sorted(z,reverse=True)),1):
            if t>=goal:return k
        return 7
    lists=[set(t) for k in range(7) for t in combinations(range(6),k)]
    def proof(savings,items):
        lo=K([savings[i] if i in items else 0 for i in range(6)])
        hi=K([savings[i] if i in items else 2*h[i] for i in range(6)])
        return lo==hi==3
    low=[];costs=[]
    for t in range(172):
        Y=bits('alt_342').copy();Y[4]=A;Y[4,0,:t]=False;Y[4,-1,:t]=True
        if t in (0,51,171):assert np.array_equal(Y,bits('alt_'+str(342-2*t)))
        # Every component touches the full interior band.
        assert Y[:,1:-1].all() and np.all(Y.sum((1,2))==v)
        dice_a=(Y&A).sum((1,2));dice_b=(Y&B).sum((1,2));loss=h-dice_a+dice_b
        assert np.all((0<=loss)&(loss<=2*h));gain=2*h-loss;assert int(gain[4])==342-2*t
        assert K(gain)==3 and proof(gain,{0,1,2,3})
        js=[len(items) for items in lists if proof(gain,items)];J=min(js)
        assert [int(gain[4]),J]==pack['curve'][t].tolist();costs.append(J)
        if J==3:assert proof(gain,{1,3,4});low.append(t)
    assert low==list(range(37,52)) and set(costs)=={3,4}
    print(json.dumps(dict(exact=True,positions=len(costs),packets_tested=64*len(costs),primary=3,total_at_ends=[costs[0],costs[-1]],three_needed=low)))
if __name__=='__main__':main()

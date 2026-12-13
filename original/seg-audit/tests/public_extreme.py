"""Falsify the geometric tightness construction by pixel and finite exhaustive tests."""
import numpy as np,sys,itertools,time,cv2
from pathlib import Path
from fractions import Fraction as F
from common import dump,save
from public_two import check_one,quota_cost
from public_split import split_solve
cv2.setNumThreads(1)

def shapes(v,d):
    assert v%8==0 and v>=16 and d in (2,3,4)
    A=np.ones((v//8+1,8),np.uint8);A[-1]=0
    def move(x,y):
        z=A.copy();z[0,x]=0;z[-1,y]=1;return z
    B=move(np.arange(d),np.arange(d));H=move([4,5],[0,1]);minus=move([0,1],[0,1]);plus=move([4,5],[6,7]);return A,B,H,minus,plus

def intersection(a,b):return int((a&b).sum())
def pixel(v,d):
    A,B,H,Hminus,Hplus=shapes(v,d);arr=(A,B,H,Hminus,Hplus)
    assert all(cv2.connectedComponents(m,connectivity=4)[0]==2 for m in arr)
    den=lambda a,b:F(2*intersection(a,b),int(a.sum())+int(b.sum()))
    assert all(int(m.sum())==v for m in arr);mini=min(den(x,y) for x,y in itertools.combinations(arr,2));assert mini>=F(v-6,v)
    values=[(den(A,X)-den(B,X))*v for X in (A,H,Hminus,Hplus)];assert values==[d,d-2,d-4,d]
    assert all(intersection(A,x)==v-2 for x in arr[2:]);return mini

def all_masks():
    v=16;cnt=0
    for d in (2,3,4):
        A,B,*_=shapes(v,d);scores=[]
        for rem,add in itertools.product(itertools.combinations(range(v),2),itertools.combinations(range(8),2)):
            z=A.ravel().copy();z[list(rem)]=0;z[v+np.array(add)]=1;z=z.reshape(A.shape);assert int(z.sum())==v and intersection(z,A)==v-2;scores.append(intersection(A,z)-intersection(B,z));cnt+=1
        assert min(scores)==d-4 and max(scores)==d
    return cnt

def main():
    distinct=checks=trials=flips=0;hist=[];total=all_masks();minima={}
    for v in (16,128,1024,8192):
        minima[str(v)]=float(min(pixel(v,d) for d in (2,3,4)))
        for n in [2,4,6,8,10,32,128,512]:
            sign=1-2*(np.arange(n)%2)
            for b in (range(2,n+1) if n<=10 else sorted({2,n//4,n//2,n-1,n})):
                d=np.r_[np.full(b-1,2),3,np.full(n-b,4)];T=int(d.sum());g=np.full(n,2/v);l=0*g;u=g*2
                res,S,need=check_one(g,l,u,sign,T/v);assert res['cost']==b and res['mandatory']==n-b and np.array_equal(~S,need)
                ex,chosen,_,_=split_solve(g,l,u,sign,T/v,S,5);assert ex['proved'] and ex['extra_lower']==n-b
                trials+=1
                if n<=10 and v==16:
                    sets=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(int);legal=sets[sets@sign==0];expenses=sets.sum(1);worst=((4-2*sets)@legal.T).max(1)
                    assert np.array_equal(worst<=T,expenses>=b);distinct+=int((expenses==b).sum());flips+=len(sets)*len(legal)
                    for L in sets[expenses==b]:
                        for i in np.flatnonzero(L==0):
                            # Hold S and ALL other entries fixed; one unknown legal mask admits a smaller certificate.
                            options=np.where(L)[0][:b-2];state=np.full(n,4);state[i]=0;state[options]=2;assert (legal@state).max()<T;checks+=1
                hist.append(dict(v=v,n=n,b=b,minimum_dice=minima[str(v)],computed=res['cost'],public_lower=res['public_min'],required_extra=ex['extra_lower'],whole_margin=(T-2*n)/v/n))
    save('public_extreme',hist);rec=dict(status='PASS',analytic_instances=trials,all_alt_masks=total,all_budget_assignment_checks=flips,all_shortest_sets=distinct,indistinguishable_witnesses=checks,min_pair_dice=minima);print(rec);dump('results/tables/public_extreme_tests.json',rec)
if __name__=='__main__':main()

"""Pixel and finite assignment oracles. Integer units, no branch-and-bound solver."""
from outside import *
from itertools import product
from scipy.ndimage import label
import json,os,time
V=Path(os.environ['V2'])
def subsets(n):return ((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(bool)
def brute(inputs,u,s,H):
    n=len(s);X=subsets(n);A=X[X@s==0];base=A@u;cost=X.sum(1)
    value=(base+(X*(inputs-u))@A.T).max(1)
    return int(cost[value<=H].min(initial=n+1))

def all_costs(x,l,u,s,H):
    n=len(s);X=subsets(n);A=X[X@s==0];size=X.sum(1)
    # For each public mask, every possible primary choice, and all legal switches.
    lower=[];upper=[]
    for y in (l,u):
        tables=np.where(X,x,y);k=np.full(len(X),n+1)
        for take,c in zip(X,size):
            good=((np.where(take,tables,u)@A.T).max(1)<=H);k[good]=np.minimum(k[good],c)
        if y is l:lower=k
        else:upper=k
    b=lower[-1];assert b==upper[-1];ok=(lower==b)&(upper==b);return int(b),int(size[ok].min()),ok

def toy():
    v=24500;a=np.array([41,41,55,55,57,0]);h=a*3;S=np.array([1,1,1,0,0,0],bool);s=np.array([1,1,1,-1,-1,-1]);n=len(s);r=np.array([40,40,20,20,0,0]);out=[];archive={}
    def shape(t):
        z=np.zeros((141,175),bool);z[:140]=1;z[0,:t]=0;z[140,:t]=1
        assert z.sum()==v and label(z)[1]==1;return z
    A=shape(0);B=np.array([shape(j) for j in h]);initial=(B&A).sum((1,2));initial=v-initial;assert np.array_equal(initial,h)
    U=2*h;L=np.zeros(n,int);H=int(initial.sum()+v*n//1000);assert U.sum()-H==600
    base=np.array([np.bincount((A.astype(int)*5+b.astype(int)*2).ravel(),minlength=8) for b in B]);V0=[]
    for t in range(h[4]+1):
        moves=3*(a-r);moves[4]=t;alt=np.array([shape(j) for j in moves]);gain=initial-((A&alt).sum((1,2))-(B&alt).sum((1,2)))
        assert np.array_equal(gain,2*moves);value=(U-gain)[4];b,joint,ok=all_costs(gain,L,U,s,H);assert b==3 and ok[15]
        if value in (0,342):assert joint==4
        if value==240:assert joint==3 and ok[26]
        out.append((int(value),joint));V0.append(min(int((A&b0).sum()) for b0 in alt))
        if value in (0,240,342):archive['alt_'+str(value)]=np.packbits(alt,axis=-1)
    archive.update(A=np.packbits(A,axis=-1),B=np.packbits(B,axis=-1),base=base,curve=np.array(out),s=s,pixel_width=175,area=v,threshold=H)
    np.savez_compressed(V/'results/pixel_worlds.npz',**archive)
    mid=[z for z,joint in out if joint==3]
    return dict(worlds=len(out),revealed_masks=64,legal_moves=int((subsets(n)@s==0).sum()),pixel_area=v,connected=True,units='1/24500',primary=3,at_0=4,at_342=4,at_240=3,interior_min=min(mid),interior_max=max(mid),interior_count=len(mid),dice_lower=(v-max(h))/v)

def small():
    rng=np.random.default_rng(5792026);tested=possible=worlds=truths=lowerchecks=0
    for case in range(315):
        n=3+case%5;s=rng.permutation(np.where(np.arange(n)%2,-1,1));l=rng.integers(-5,4,n);u=l+rng.integers(1,8,n);x=rng.integers(l,u+1);i=case%n;k=case%n;H=int(rng.integers(-1,14));z=tau(x,u,s,H,k,i,20)
        for val in range(int(l[i]),int(u[i])+1):
            a=x.copy();a[i]=val;ans=brute(a,u,s,H)<=k;assert (val<=z)==ans,(case,s,x,u,H,k,i,val,z,ans);tested+=1
        if case>=210 or n>6:continue
        X=subsets(n);sw=X[X@s==0];H=int(rng.integers(max(sw@x),max(sw@u)+1));b,joint,ok=all_costs(x,l,u,s,H);poss=np.flatnonzero(ok);W=X[rng.choice(poss)];U=np.where(~W)[0]
        if len(U)>3:W[U[:-3]]=True;U=np.where(~W)[0]
        d=np.array([l,np.where(W,x,0),u]);bound,m,q=guard(d,d,s,H,H,W,b);assert bound<=joint
        for vals in product(*[range(l[j],u[j]+1) for j in U]):
            y=x.copy();y[U]=vals;bn,j,good=all_costs(y,l,u,s,H);assert b==bn and bound<=j<=W.sum();worlds+=1
        lowerchecks+=1
    return dict(discrete_cases=315,threshold_checks=tested,guard_cases=lowerchecks,completion_checks=worlds)
if __name__=='__main__':
    t=time.perf_counter();a=toy();print(a);z=small();print(z);(V/'results/external_unit.json').write_text(json.dumps(dict(pixel=a,finite=z,seconds=time.perf_counter()-t,passed=True),indent=2,default=lambda x:x.item()))

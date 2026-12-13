"""Small-table exact audit of both packet objectives. Independent enumeration of masks of disclosed rows."""
from core3 import *
from organize3 import facts,begin,optimize
from public_geometry import eye,verify
from fractions import Fraction as F
import tempfile

def brute(raw,level,margin,primary):
 n=len(raw);s=1-2*nom(n);sets=np.array(list(itertools.product([False,True],repeat=n)),bool);cost=sets.sum(1);exch=sets[sets@s==0]
 a0,g0=[],[];ends=[]
 for w in raw:
  x,y=w[0];a,g,u,h=eye(tuple((x+y).tolist()),tuple(y.tolist()),int(sum(y)) if level else -1,int(sum(y[4:])) if level==2 else -1);a0.append(a);g0.append(h);ends.append((g,u))
 gap=sum(a0);sgn=1 if gap>0 else -1;H=abs(gap)+n*F(margin,1000);arr=[[sgn*(a-b) for b in l]for a,l in zip(a0,ends)];lo=np.array([min(z) for z in arr],object);hi=np.array([max(z) for z in arr],object);act=np.array([sgn*(a-h) for a,h in zip(a0,g0)],object)
 def success(z):return max(sum(z[m]) for m in exch)<=H
 good=[m for m in sets if success(np.where(m,act,hi))];assert len(good);b=min(int(m.sum()) for m in good);assert b==int(primary.sum()) and success(np.where(primary,act,hi))
 # A shorter primary would use exactly b-1 slots by monotonicity. Evaluate each permitted reassignment at the optimistic completion.
 picks=sets[cost==b];smaller=sets[cost==b-1];primaries=[x for x in picks if success(np.where(x,act,hi))];target=[n,n]
 for W in sets[cost>=b]:
  if any(success(np.where(x,np.where(W,act,lo),hi))for x in smaller):continue
  if W[primary].all():target[0]=min(target[0],int(W.sum()))
  if any(W[z].all() for z in primaries):target[1]=min(target[1],int(W.sum()))
 return target

def test():
 rng=np.random.default_rng(120313);num=0;nontr=0;improved=0;ambiguous=[];rejected=[];start=time.perf_counter()
 with tempfile.TemporaryDirectory(dir=V/'cache') as d:
  for j in range(650):
   n=4+j%4;raw=rng.integers(1,32,(n,1,2,8));tier=j%3;margin=[0,1,20][(j//3)%3];
   if 285<=j<343:
    raw=np.zeros((6,1,2,8),np.int64);tier=1;margin=1
    for ix,(a,r) in enumerate(zip([41,41,55,55,57,0],[40,40,20,20,j-285,0])):
     raw[ix,0,1,[7,5,2]]=[24500-3*a,3*r,3*(a-r)];raw[ix,0,0,[0,5,2]]=[1000-3*a,3*(a-r),3*r]
   meta,pack=facts(raw,tier,margin)
   if pack is None:
    if meta['status']=='rounding':rejected.append(j)
    continue
   p,up,down,S0=pack;w=begin(down,p['s'],S0);expected=brute(raw,tier,margin,S0);sol=[]
   for fix in (True,False):
    path=Path(d)/str(fix)/f'{j}.npz';w,out=optimize(pack,w,fix,path,5)
    truth=expected[int(not fix)];assert out['lb']<=truth<=out['ub'];assert verify(path)['primary']==int(S0.sum())
    if out['closed']:assert out['lb']==truth
    else:
     assert out['stop']=='rounding';ambiguous.append(dict(j=j,fixed=fix,lb=out['lb'],ub=out['ub'],exact=truth))
    sol.append(int(w.sum()) if out['closed'] else None)
   if None in sol:continue
   assert sol==expected,(j,sol,expected);num+=1;nontr+=int(sol[0]>int(S0.sum()));improved+=int(sol[0]>sol[1]);
   if num>=180 and j>=343:break
 print('covered',num,'nontrivial',nontr,'improved',improved)
 assert num>=105 and nontr>0 and improved>0
 res=dict(primary_rounding=rejected,unresolved=ambiguous,tested=j+1,accepted=num,nontrivial=nontr,improved=improved,passed=True,elapsed=time.perf_counter()-start);print(res);save(O/'organizer_unit.json',res)
if __name__=='__main__':test()


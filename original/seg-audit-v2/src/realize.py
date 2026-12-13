"""Attainable eight-cell counts for a replacement. No unobserved masks are read."""
from outside import *
from public_geometry import dc

def best_area(a,b,c):
    if a==0:return 0
    if b==0:return a
    lo=d=a-c;hi=a
    while lo<hi:
        t=(lo+hi)//2
        if a*(b+t)*(b+t+1)>(b+d)*(a+t)*(a+t+1):lo=t+1
        else:hi=t
    return lo

def extreme(base,h,over,orient):
    base=list(map(int,base));a=sum(base[1::2]);b=sum(base[j] for j in (2,3,6,7));c=base[3]+base[7]
    if h<0:h=best_area(a,b,c) if orient==1 else best_area(b,a,c)
    wa=max(1,b+h);wb=max(1,a+h);weight=[orient*((wa if j&1 else 0)-(wb if j&2 else 0)) for j in range(8)]
    groups=[(range(8),h)] if over<0 else [(range(4),h-over),(range(4,8),over)]
    out=np.zeros(8,np.int64)
    for ids,need in groups:
        for j in sorted(ids,key=lambda t:-weight[t]):
            count=min(need,base[j]);out[j]=count;need-=count
        assert need==0
    return out

def loss(data,i,Y):
    w=data['packet'];total=F(0)
    for a,y,h,o in zip(w['base'][i],Y,w['area'][i],w['overlap'][i]):
        x,lo,hi,v=eye(tuple(map(int,a)),tuple(map(int,y)),int(h),int(o));total+=x-v
    return data['sign']*total/len(Y)

def ends(data,i):
    p=data['packet'];result=[]
    for orient in (data['sign'],-data['sign']):
        out=np.array([extreme(base,int(h),int(o),orient) for base,h,o in zip(p['base'][i],p['area'][i],p['overlap'][i])]);result.append(out)
    l,_,u=data['values'][i];assert loss(data,i,result[0])==l and loss(data,i,result[1])==u
    return result

def move_path(data,i,X,Y):
    # A sequence of integer subcounts. At fixed area move a pixel at a time in a stratum.
    # Without area constraints insert the required target pixels and then delete the others.
    p=data['packet'];ops=[]
    for t,(x,y) in enumerate(zip(X,Y)):
        diff=y-x
        if p['area'][i,t]<0:
            for j in np.argsort(-diff):
                if diff[j]:ops.append((t,int(j) if diff[j]<0 else -1,int(j) if diff[j]>0 else -1,abs(int(diff[j]))))
        else:
            for ids in ([range(4),range(4,8)] if p['overlap'][i,t]>=0 else [range(8)]):
                for j in ids:
                    if diff[j]>=0:continue
                    for k in ids:
                        if diff[k]<=0:continue
                        z=min(-diff[j],diff[k]);ops.append((t,j,k,int(z)));diff[j]+=z;diff[k]-=z
                        if not diff[j]:break
                assert not any(diff[j] for j in ids)
    def construct(num):
        Z=X.copy()
        for t,j,k,count in ops:
            if not num:break
            m=min(num,count);num-=m
            if j>=0:Z[t,j]-=m
            if k>=0:Z[t,k]+=m
        return Z
    size=sum(x[3] for x in ops);assert np.array_equal(construct(size),Y)
    return construct,size

def lift(data,i,L,U,which='any'):
    low,_,high=data['values'][i];A,B=ends(data,i);valid=lambda v:floor(v)>L and ceil(v)<=U
    if which!='inside' and valid(high):return B,high,'upper'
    if which!='inside' and valid(low):return A,low,'lower'
    if which=='ends' or ceil(low)>U or floor(high)<=L or U<=L:return None
    gen,n=move_path(data,i,A,B);a,b=0,n
    while b-a>1:
        m=(a+b)//2;y=gen(m);value=loss(data,i,y)
        if valid(value) and low<value<high:return y,value,'inside'
        if floor(value)<=L or value==low:a=m
        else:b=m
    return None

def reconstruct(data,triple,sub,where,thresholds,file):
    j,h,i=map(int,triple);pack={k:v.copy() for k,v in data['packet'].items()};Y=pack['backup'];Y[[j,h]]=-1;Y[i]=sub;W=Y[:,0,0]>=0;assert W.sum()==data['visible'].sum()-1
    s=data['s'];b=data['b'];value=loss(data,i,sub);L,U=map(int,thresholds);assert floor(value)>L and ceil(value)<=U
    assert interval_one(data,j,h,i)==(L,U)
    l,g,u=data['up'];v=np.where(W,g,u);v[i]=ceil(value);p,A,r=scores(v,u,s);res=A.sum(1)-largest(r,b);best=int(res.argmin());assert res[best]<=floor(data['cut'])
    col=np.flatnonzero(W);S=np.zeros(len(W),bool);S[col[np.argsort(-r[best,col],kind='stable')[:b]]]=True
    if where=='fixed':
        S=pack['S'].copy();best=int((A.sum(1)-r[:,S].sum(1)).argmin());assert (A[best].sum()-r[best,S].sum())<=floor(data['cut'])
    pack['S']=S
    # Choose an adjacent binary float so the public floor recovers an integer price.
    ptr=int(p[best]);z=ptr/D
    if floor(F(float(z)))<ptr:z=np.nextafter(z,np.inf)
    assert floor(F(float(z)))==ptr;pack['price']=np.array(z)
    file.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(file,**pack);q=verify(file);assert q['primary']==b
    return dict(dropped=[j,h],added=i,slot_value=str(value),L=L,U=U,level=int(pack['level']),new_total=int(W.sum()),new_b=b,swapped_primary=int((S&~data['packet']['S']).sum()))

"""Exact 4x5 and 5x6 pixel experiments. No threshold, price, sorting, or extreme-world reduction in the truth calculation."""
from common4 import *
from itertools import combinations,product
from math import comb

n=6;quota=[1,1,1,-1,-1,-1];tol=F(1,50)
def configure(old):
    global width,N,area,moves,A,B
    width,N,area,moves=(5,20,17,[2,2,3,3,3,0]) if old else (6,30,25,[3,3,4,4,4,0])
    A=(1<<area)-1;B=[A^((1<<h)-1)^(((1<<h)-1)<<area) for h in moves]
def bits(m):return '/'.join(''.join('1' if (m>>i)&1 else '0' for i in range(j,j+width)) for j in range(0,N,width))
def score(a,r):return F(2*(a&r).bit_count(),a.bit_count()+r.bit_count())
def make_masks():
    all_masks=[sum(1<<p for p in occupied) for occupied in combinations(range(N),area)]
    assert len(set(all_masks))==comb(N,area)==(1140 if N==20 else 142506);rep=[];freq=[];starts=[];rows=[]
    for i,b in enumerate(B):
        gap=score(A,A)-score(b,A);starts.append(gap);dct=defaultdict(list)
        for mask in all_masks:
            w=(gap-(score(A,mask)-score(b,mask)))*area;assert w.denominator==1;dct[int(w)].append(mask)
        freq.append([len(dct[t]) for t in sorted(dct)])
        assert sorted(dct)==list(range(len(dct)));rep.append([dct[t][0] for t in sorted(dct)])
        for k in sorted(dct):rows.append(dict(row=i+1,loss_units=k,denominator=area,count=len(dct[k]),A=bits(A),B=bits(b),initial=bits(A),example=bits(dct[k][0])))
    return sum(starts),freq,rep,rows

def truth():
    # Exhaustively calculate the maximum achievable reversal for each full table.
    gap,freq,rep,rows=make_masks();shape=tuple(map(len,rep));X=np.array(list(product(*[range(k) for k in shape])),np.int64)
    sets=np.array(list(range(1<<n)));take=((sets[:,None]>>np.arange(n))&1).astype(bool);legal=take[(take@quota)==0]
    assert len(legal)==20
    threshold=(gap+n*tol)*area
    safe=((X@legal.T).max(1)*threshold.denominator<=threshold.numerator).reshape(shape)
    size=take.sum(1);K=np.full(shape,n+1,dtype=np.int8);proved=[]
    # For any S, explicitly ask whether EVERY matching table is safe. No use of the largest gain vector.
    for k in sets:
        q=safe.all(axis=tuple(np.flatnonzero(~take[k])),keepdims=True)
        proved.append(q);K=np.where(q,np.minimum(K,int(size[k])),K)
    assert np.array_equal(K<=n,safe)
    mini=[];maxi=[];J=np.full(shape,n+1,dtype=np.int8);records=[]
    for k in sets:
        unseen=tuple(np.flatnonzero(~take[k]));mi=K.min(axis=unseen,keepdims=True);ma=K.max(axis=unseen,keepdims=True)
        best=np.full(ma.shape,n+1,np.int8)
        for sub in sets[(sets&k)==sets]:best=np.where(proved[sub],np.minimum(best,int(size[sub])),best)
        # Also require a common explicit S within this disclosure, not just equality of K.
        assert np.array_equal(best,ma)
        exact=(mi==ma)&(ma<=n);J=np.where(exact,np.minimum(J,int(size[k])),J);mini.append(mi);maxi.append(ma)
    assert np.all(K<=J) and np.all(J[safe]<=n)
    mnJ=[J.min(axis=tuple(np.flatnonzero(~take[k])),keepdims=True) for k in sets]
    mxJ=[J.max(axis=tuple(np.flatnonzero(~take[k])),keepdims=True) for k in sets]
    return dict(shape=shape,masks=rows,threshold=threshold,rep=rep,initial=gap,X=X,K=K,J=J,sets=sets,take=take,size=size,mini=mini,maxi=maxi,mnJ=mnJ,mxJ=mxJ,legal=legal)

def index(W,values):return tuple(int(a) if w else 0 for w,a in zip(W,values))
def inspect(state,k,vec):
    # Only this comparison uses the production interval code. Values are exact whole units here.
    from kernels4 import Sweep,cached,pairs_for,direct
    take,mi,ma=state['take'],state['mini'],state['maxi'];W=take[k];b=int(mi[k][vec]);m=int(W.sum());assert b==ma[k][vec] and 2<=b<m<n
    s=np.array(quota,np.int64);upper=np.array(state['shape'],np.int64)-1;tri=np.array([np.zeros(n,np.int64),np.array(vec,np.int64),upper]);cut=int(state['threshold']);p=pairs_for(W);ids=np.flatnonzero(~W);out=[]
    for lower,c in [(True,b-1),(False,b)]:
        t=Sweep(tri,s,cut,W,c,lower);z=t.query(p);assert np.array_equal(z,cached(t,p)) and np.array_equal(z,direct((W,s,cut,c,lower),p,tri));out.append(z)
    found=False;ends=False;allowed=[];num=trial=0
    for a,(j,h) in enumerate(p):
        for r,i in enumerate(ids):
            w=(k^(1<<int(j))^(1<<int(h)))|(1<<int(i));num+=1
            for val in range(state['shape'][i]):
                v=list(vec);v[i]=val;at=index(take[w],v);lo=mi[w][at]>=b;hi=ma[w][at]<=b;trial+=1
                assert lo==(val>=out[0][a,r]) and hi==(val<=out[1][a,r]),(vec,k,b,j,h,i,val,lo,hi,out)
                if lo and hi:
                    found=True;ends=ends or val in (0,upper[i]);allowed.append([int(j+1),int(h+1),int(i+1),int(val),int(w)])
    best=int(state['mnJ'][k][vec]);worst=int(state['mxJ'][k][vec]);assert best<=worst<=m and (not found or best<m)
    return dict(public_bits=k,losses=','.join(str(v) if ok else '-' for ok,v in zip(W,vec)),b=b,m=m,min_J=best,max_J=worst,any_shorter=int(best<m),local=int(found),endpoints=int(ends),only_interior=int(found and not ends),triples=num,values=trial,accepted=len(allowed)),allowed

def main(stage,old):
    configure(old);prefix='pixel4x5' if old else 'pixel'
    assert sha(P/'revisions.md')==load(P/'revision_lock.json')['Hash'].lower()
    confirm();check(120);pilot=stage=='pilot';assert pilot or stage=='full';assert sha(P/'pixel_extension.md')==load(P/'pixel_lock.json')['Hash'].lower()
    from kernels4 import verify_core
    verify_core();lock('pixel_code',[Path(__file__).resolve(),P/'pixel_lock.json',P/'revision_lock.json'])
    if not pilot:assert load(O/f'{prefix}_pilot.json')['passed']
    st=truth();shape=st['shape'];assert shape==((5,5,7,7,7,1) if old else (7,7,9,9,9,1));k=15;obs=(0,0,3,3,0,0) if old else (0,0,5,5,0,0);cap=shape[4]-1
    if pilot:
        a,choices=inspect(st,k,obs);series=[]
        for saving in range(cap+1):
            v=list(obs);v[4]=cap-saving;idx=tuple(v);j=int(st['J'][idx]);b=int(st['K'][idx]);series.append(dict(saving=saving,loss=cap-saving,K=b,J=j,example=bits(st['rep'][4][cap-saving])))
        assert all(x['K']==3 for x in series)
        if old:
            # Post-failure replay of the negative control. Retain the original, disproved prediction.
            assert [x['J'] for x in series]==[4,4,4,4,3,3,3] and a['endpoints']==1
            assert sorted(x[3] for x in choices)==[0,1,2,2,2,2]
        else:
            assert all(x['J']==4-int(x['saving']==6) for x in series) and a['only_interior']==1
            assert len(choices)==4 and all(x[2:4]==[5,2] for x in choices)
        print(a,choices);save(O/f'{prefix}_pilot.json',dict(at=now(),passed=True,original_prediction_supported=not old,mask_pixels=N,threshold=str(st['threshold']),gap=str(st['initial']),panel=a,choices=choices,curve=series));return
    data=[];allstates=0;stable=0
    for k in range(64):
        W=st['take'][k];mi=st['mini'][k];ma=st['maxi'][k];allstates+=mi.size;stable+=int(((mi==ma)&(ma<=n)).sum());m=int(W.sum())
        if not 3<=m<6:continue
        for p in np.argwhere((mi==ma)&(mi>=2)&(mi<m)):
            vec=tuple(map(int,p));row,_=inspect(st,k,vec);data.append(row)
    writecsv(O/f'{prefix}_masks.csv',st['masks']);writecsv(O/f'{prefix}_public_states.csv',data)
    count=Counter(zip(map(int,st['K'].ravel()),map(int,st['J'].ravel())))
    writecsv(O/f'{prefix}_world_counts.csv',[dict(K=x,J=y,worlds=v) for (x,y),v in sorted(count.items())]);result=dict(at=now(),passed=True,mask_pixels=N,worlds=len(st['X']),score_domains=shape,masks_per_row=comb(N,area),legal=len(st['legal']),disclosures=len(st['sets']),public_states=allstates,certified=stable,compared=len(data),ambiguous=sum(r['min_J']<r['max_J'] for r in data),local_misses=sum(r['any_shorter']-r['local'] for r in data),**{key:sum(r[key] for r in data) for key in ['any_shorter','local','endpoints','only_interior','triples','values','accepted']});print(result);save(O/f'{prefix}_full.json',result)
if __name__=='__main__':
    for old in (True,False):
        tag='pixel4x5' if old else 'pixel'
        if not (O/f'{tag}_{sys.argv[1]}.json').exists():main(sys.argv[1],old)

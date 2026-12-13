from public_extreme import *
if __name__=='__main__':
    rows=[]
    for n,v,m in itertools.product((8,32,128,512),(16,64,128,512,1024,8192),(1,20)):
        for b in sorted(set((2,n//4,n//2))):
            q=n*v*m//1000+2*b-1;data=dict(n=n,v=v,b=b,margin=m/1000,applicable=int(q<=2*n));rows.append(data)
            if q>2*n:continue
            d=[2]*(q//2)+[3]*(q%2)+[4]*(n-(q+1)//2);assert len(d)==n;assert sum(d)==4*n-q
            mini=min(pixel(v,z) for z in set(d));H=F(sum(d),v)+F(n*m,1000);g=np.full(n,2/v);s=1-2*(np.arange(n)%2);l=0*g;u=2*g
            assert F(4*n-2*b,v)<H<F(4*n-2*b+2,v)
            res,S,need=check_one(g,l,u,s,float(H));assert res['cost']==b and need.sum()==n-b
            ex,T,_,_=split_solve(g,l,u,s,float(H),S,5);assert ex['proved'] and ex['extra_lower']==n-b
            data.update(computed=res['cost'],extra=ex['extra_lower'],minimum_dice=float(mini),actual_gap=(sum(d)-2*n)/(v*n))
    save('public_extreme_margin',rows);print('applicable',sum(r['applicable']for r in rows),'/',len(rows))

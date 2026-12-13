"""Try smaller budgets first on the one RIGA stress instance without a closed total."""
from private_price import *

def ascending(first,limit):
    j=122;r,C,P,T,b=setup('pilot',j);start=time.perf_counter();last=start+limit;rows=[];assert time.time()+limit<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()
    for total in range(first,246):
        if time.perf_counter()>=last:break
        model=Fixed(C,P,T,b,int(r['n'])-total,last,True);ok=model.start();info=dict(task=j,total=total,excluded=ok,**model.stats());rows.append(info);print('finish',info);store('price_ascending_122',rows)
        if ok is False:
            W,S,p=model.W;assert total>=238;np.savez_compressed(PK/'pilot_pack_internal'/f'{j}_{total}.npz',W=W,S=S,p=p)
        if ok is not True:break
if __name__=='__main__':ascending(*map(int,sys.argv[1:]))

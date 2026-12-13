"""Generate complete threshold/budget summaries. Never count scenarios as independent datasets."""
import collections,sys,itertools
import numpy as np
from common import read,save
POLICIES='random model_disagreement absolute_nominal potential signed_nominal quota_pair active_quota width'.split()
BUDGETS=(5,10,20,40,60,80,100)

def main(family,mode):
    base=family+'_'+mode;rows=read(base);groups=collections.defaultdict(list);summary=[];trade=[];detail=[];bypair=collections.defaultdict(list)
    for r in rows:
        panel=r['target'] if family!='ima' else r['refs'];n=int(r['n']);flip=int(r['flip']);margin=float(r['margin']);tier=r['tier']
        for group in ('pooled',panel):
            for why in ('all','flip' if flip else 'exclude'):groups[(group,margin,tier,why)].append(r)
        bypair[(panel,r.get('site',''),r['a'],r['b'],margin,tier)].append(r)
    for (group,margin,tier,why),ss in groups.items():
        N=np.array([int(r['n'])for r in ss]);key=dict(dataset=family,panel=group,margin=margin,tier=tier,decision=why,scenarios=len(ss),flip_scenarios=sum(int(r['flip'])for r in ss))
        def col(field,dtype=float):return np.array([r[field]for r in ss],dtype)
        strict=col('strict_min',int);sign=col('sign_min',int);assert np.all((sign>=0)&(sign<=strict)&(strict<=N))
        if mode=='spatial':
            dx=col('direct');xor=col('xor');side=col('summary_cost');assert (dx>0).all() and (xor>0).all()
        for rule,minimum,prefix in [('explicit',strict,''),('sign',sign,'sign_')]:
            for method in ['hindsight',*POLICIES]:
                name=('strict_min' if rule=='explicit' else 'sign_min') if method=='hindsight' else prefix+method
                if name not in ss[0]:continue
                cost=col(name,int);assert ((cost>=minimum)&(cost<=N)).all();fraction=cost/N
                record=dict(**key,rule=rule,method=method,count_mean=cost.mean(),count_median=np.median(cost),fraction_mean=fraction.mean(),fraction_median=np.median(fraction),fraction_q05=np.quantile(fraction,.05),fraction_q95=np.quantile(fraction,.95),excess_fraction_mean=((cost-minimum)/N).mean(),zero_n=int((cost==0).sum()),zero_fraction=(cost==0).mean(),full_fraction=(cost==N).mean(),**{f'within_{v}pct':(cost*100<=v*N).mean() for v in BUDGETS});summary.append(record)
                if mode=='spatial':
                    bytefield=('strict' if rule=='explicit' else 'sign') if method=='hindsight' else prefix+method
                    total=col(bytefield+'_xor_bytes');assert (total>=side).all() and (total<=side+xor).all()
                    trade.append(dict(**key,rule=rule,method=method,items_fraction=np.median(fraction),interval_mean=col('mean_width').mean(),summary_bytes_median=np.median(side),total_bytes_median=np.median(total),summary_vs_xor_median=np.median(side/xor),total_vs_xor_median=np.median(total/xor),total_vs_xor_mean=np.mean(total/xor),total_vs_direct_median=np.median(total/dx),pooled_bytes_ratio_xor=total.sum()/xor.sum(),smaller_than_xor=np.mean(total<xor),smaller_than_direct=np.mean(total<dx)))
    for (panel,site,a,b,margin,tier),ss in bypair.items():
        f=lambda key:np.array([int(r[key])/int(r['n'])for r in ss]);detail.append(dict(panel=panel,site=site,a=a,b=b,margin=margin,tier=tier,draws=len(ss),flips=sum(int(r['flip'])for r in ss),**{name:np.median(f(name))for name in ('strict_min','sign_min',*POLICIES)if name in ss[0]}))
    save(base+'_budget',summary);save(base+'_by_pair',detail)
    if trade:save(base+'_bytes',trade)
    print(base,'rows',len(rows),'groups',len(groups),'metrics',len(summary),'pair level',len(detail),'trade',len(trade))
    for r in summary:
        if r['panel']=='pooled' and r['margin']==0 and r['tier'] in ['none','area_overlap','polar32','polar128','center32'] and r['rule']=='sign' and r['decision']=='all' and r['method'] in ('hindsight','active_quota'):
            print(r['tier'],r['method'],r['scenarios'],r['flip_scenarios'],'median %.4f zero %.4f'% (r['fraction_median'],r['zero_fraction']))
if __name__=='__main__':
 for family in sys.argv[1:]:
    main(family,'queries')
    if family!='riga':main(family,'spatial')

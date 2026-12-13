"""Posthoc extension only. Preserve the original 90 s bounds and solutions."""
import numpy as np,time,itertools,datetime,sys,os
from common import save,read,dump
from retention import matrix,trim,radius,strengthened
from pathlib import Path

def rerun(seconds):
    prior=read('pap_retention_joint');data=dict(np.load('results/scores/pap.npz'));kept=dict(np.load('results/witnesses/pap_joint_retention.npz'));result=[];witness={}
    for j,x in enumerate(prior):
        if int(x['closed']):continue
        if time.time()>datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp():raise TimeoutError('deadline')
        t=j//3;b=int(x['retained']);h,base=matrix(data['values'][0,t],data['pairs']);key=f'common_{t}_{b}';sel=kept[key];F=np.array([trim(z)[b//2][0]for z in h.T])/len(h);start=time.perf_counter();assert abs(max(radius(h,sel))-float(x['upper']))<1e-10
        print('start',key,'limit',seconds,'prior',x['lower'],x['upper']);stats,chosen=strengthened(h,b,sel,F,seconds);val=radius(h,chosen);assert len(np.unique(chosen))==b and abs(max(val)-stats['upper'])<1e-10
        lb=max(stats['lower'],float(x['lower']));ub=stats['upper'];assert lb<=ub+1e-8 and ub<=float(x['upper'])+1.e-10
        row=dict(target=x['target'],b=b,limit=seconds,prior_lb=x['lower'],prior_ub=x['upper'],extended_lb=stats['lower'],lower=lb,upper=ub,relative_gap=max(0,ub-lb)/ub,closed=int(ub-lb<=1e-9),seconds=time.perf_counter()-start,stable=int(sum(np.abs(base)>val+1.e-10)))
        result.append(row);witness[key]=chosen;print(row);save('pap_joint_extra',result);np.savez_compressed('results/witnesses/pap_joint_extra.npz',**witness)
if __name__=='__main__':rerun(int(sys.argv[1]))

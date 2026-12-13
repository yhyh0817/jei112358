"""Join untouched 60-second records and explicitly labelled extra-budget results, then revalidate."""
from pathlib import Path
import numpy as np,json,sys,subprocess,hashlib
from common import read,save,dump
from public_two import ROOT,make,quota_cost
from public_counts import export

def main(family):
    prior=read('public_global_'+family);ref={int(x['task']):x for x in prior};extra={int(x['task']):x for x in read('public_more_'+family)}
    assert set(extra)=={j for j,r in ref.items() if int(r['proved'])==0}
    out=ROOT/(family+'_final');out.mkdir(exist_ok=True);results=[]
    for j,(meta,g,l,u,s,H) in enumerate(make(family)):
        if j not in ref:continue
        r=ref[j];lo=int(r['global_lb']);hi=int(r['global_ub']);name='global';time2=0
        if j in extra:
            t=extra[j];lo=int(t['lower']);hi=int(t['upper']);assert int(r['global_lb'])<=lo<=hi<=int(r['global_ub']);name='more';time2=t['seconds']
        with np.load(ROOT/(family+'_'+name)/f'{j}.npz') as f:z=dict(f)
        S=z['S'];Y=np.isfinite(z['released']);b=int(S.sum());assert Y.sum()==hi+b and np.array_equal(z['released'][Y],g[Y]);assert int(r['primary'])==b and S[Y].sum()==b
        assert quota_cost(np.where(S,g,u),u,s,H)[0]==quota_cost(np.where(Y,g,l),u,s,H)[0]==b
        np.savez_compressed(out/f'{j}.npz',**z);results.append(dict(**r,extra_time=time2,final_lb=lo,final_ub=hi,final_proved=int(lo==hi),final_total=b+hi,initial_total=b+int(r['primary_ub']),total_without_secondary=b))
    assert len(results)==len(prior);save('public_final_'+family,results);print('independent partial packages',len(results));export(family,'final','final_counts')
    d=Path('results/tables')
    for check,dirpath,code in [('public_only',out,'public_verify'),('public_geometry',ROOT/(family+'_final_counts'),'public_geometry')]:
        dest=d/(code+'_'+family+'_final.json');subprocess.run([sys.executable,'-I','tests/'+check+'.py',str(dirpath),str(dest)],check=True);verified=json.loads(dest.read_text());assert verified['checked']==len(results)
    print('closed',sum(x['final_proved']for x in results),'/',len(results))
if __name__=='__main__':main(sys.argv[1])

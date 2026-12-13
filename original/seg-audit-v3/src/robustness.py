"""Post-hoc subsets of the original tasks. No model fitting or re-optimization."""
from core3 import *

def evaluate(g):
 a=readcsv(O/f'{g}_cases.csv');assert len(a)==108 and load(O/f'{g}_pass.json')['passed'];space={int(r['task']):r for r in readcsv(O/f'{g}_spatial_summary.csv')} if g in ('confirm','screened') else {};output=[]
 for label in ['all','omit_unet_cup','omit_unet']:
  v=[r for r in a if label=='all' or 'unet' not in (r['model_a'],r['model_b']) or (label=='omit_unet_cup' and r['target']=='disc')];assert len(v)==dict(all=108,omit_unet_cup=81,omit_unet=54)[label]
  comp=[z for z in v if z['both']=='1'];rr=[z for z in v if z['main']=='1'];ii=[z for z in rr if z['classification']=='interior'];pair=lambda rows:len({(q['model_a'],q['model_b']) for q in rows});idx=lambda q:int(q['task']);s=dict(group=g,scope=label,settings=len(v),flip=sum(z['status']=='flip' for z in v),compared=len(comp),fixed=sum(int(z['fixed_ub']) for z in comp),joint=sum(int(z['joint_ub']) for z in comp),improved=sum(int(z['min_saving'])>0 for z in comp),nontrivial=len(rr),endpoint=sum(z['classification']=='endpoint'for z in rr),interior=len(ii),pairs=pair(ii),open=sum(z['classification']=='open'for z in rr),proved=sum(z['classification']=='proved'for z in rr),actual=sum(int(z['actual'])for z in rr),actual_interior=sum(int(z['actual_interior'])for z in rr))
  if space:
   for lab in ('main','strict'):
    good=[z for z in rr if space[idx(z)][lab+'_interior']=='1'];s[lab+'_interior']=len(good);s[lab+'_pairs']=pair(good);s[lab+'_different']=sum(int(space[idx(z)][lab+'_same'])==0 for z in good)
  output.append(s);print(s)
 return output
if __name__=='__main__':
 if len(sys.argv)>1:evaluate(sys.argv[1])
 else:writecsv(O/'external_model_sensitivity.csv',[row for g in ['confirm','dedup','matched','screened'] for row in evaluate(g)])

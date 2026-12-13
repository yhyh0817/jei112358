"""Offline, standard-library replay of manuscript tables. No training, downloads or patient files."""
from pathlib import Path
from collections import Counter
import csv,json,hashlib,statistics,itertools,math
P=Path(__file__).resolve().parents[1]/'results'
def j(n):return json.loads((P/n).read_text(encoding='utf-8-sig'))
def csvrows(n):
 with (P/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def tot(R,*k):return tuple(sum(int(r[v]) for r in R) for v in k)
def main():
 if not __debug__: raise RuntimeError('Assertions are required. Disable -O.')
 index=j('index.json')
 for f,(_,digest) in index.items(): assert hashlib.sha256((P/f).read_bytes()).hexdigest()==digest,f
 print('Frozen inputs:',len(index),'SHA-256 checks passed.')
 inv=j('v4_full_inventory.json'); assert len(inv)==253 and len(set(r['name'] for r in inv))==253
 for x in inv:assert x['total']==math.comb(x['m'],2)*(x['n']-x['m'])
 A=csvrows('v4_ablation_cases.csv'); ab=[r for r in A if r['mode']=='strict']; assert len(ab)==253
 for grp in ['original','transfer','confirm','all']:
  rr=[r for r in ab if r['group']==grp or grp=='all'];n=tot(rr,'total','upper','lower','separate','same','ends'); print(grp,len(rr),n)
  ref=next(r for r in csvrows('v4_ablation_summary.csv') if r['group']==('original_all' if grp=='original' else grp) and r['mode']=='strict'); assert n==tot([ref],'total','upper','lower','separate','same','ends')
 assert n==(235737242,5074912,54020420,16836,12216,6469)
 for r in ab:
  out=next(z for z in A if z['mode']=='outer' and z['name']==r['name']);assert all(out[k]==r[k] for k in ('same','ends','separate'))
 assert sum(int(r['same'])==0<int(r['separate']) for r in ab)==20
 X=csvrows('v3_confirm_cases.csv');stable=[r for r in X if r['status']=='stable'];assert len(X)==108 and len(stable)==96
 assert all(int(r['joint_closed'])==int(r['fixed_closed'])==1 for r in stable)
 assert tot(stable,'b','fixed_ub','joint_ub')==(12726,13258,13046);assert sum(int(r['fixed_ub'])>int(r['joint_ub']) for r in stable)==61
 C=csvrows('v4_final_candidate_cases.csv'); assert len(C)==50
 assert {r['task'] for r in C}=={r['task'] for r in stable if int(r['b'])<int(r['joint_ub'])}
 for r in C:
  assert int(r['both_separately'])==int(r['conflict'])+int(r['same']) and int(r['same'])==int(r['integer_gap'])+int(r['realizable'])
  assert r['status']==('endpoint' if int(r['endpoint']) else 'interior' if int(r['realizable']) else 'open')
 assert Counter(r['status'] for r in C)==dict(endpoint=24,interior=13,open=13)
 assert tot(C,'both_separately','conflict','same','realizable','integer_gap')==(3862,1314,2548,2545,3)
 G=csvrows('v3_confirm_spatial_summary.csv');assert sum(int(r['strict_interior']) for r in G)==11
 assert sum(int(r['actual'] or 0) for r in X)==4 and not any(int(r['actual_interior'] or 0) for r in X)
 print('Confirmation: 108 settings, 96 stable, 50 augmented. Endpoints 24, interior only 13, unresolved 13.')
 L=j('v4_lattice_proof.json')['proofs'];assert len(L)==3 and not any(r['relaxed_hits'] for r in L)
 W=csvrows('v4_full_witness_check.csv'); assert Counter(r['status'] for r in W)=={'excluded':1314,'verified':2545,'unverified':3}
 assert {(int(r['task']),int(r['drop']),int(r['drop2']),int(r['add'])) for r in W if r['status']=='unverified'}=={(r['task'],*r['drop'],r['add']) for r in L}
 Q=[r for r in csvrows('v4_full_policy_pairs.csv') if r['group']=='confirm' and r['status']=='stable'];assert len(Q)==32
 for i,expected in enumerate([(5564,5598,34),(4573,4650,77),(2589,2798,209)]):
  t=tot(Q,'K'+str(i),'J'+str(i),'extra'+str(i));print('Policy',i,t);assert t==expected
 assert all(int(r['J2'])<int(r['J0']) for r in Q) and sum(int(r['extra2'])>int(r['extra0']) for r in Q)==19
 for r in csvrows('v3_external_sensitivity.csv'):assert int(r['interior'])==dict(confirm=13,dedup=11,matched=14,screened=19)[r['group']]
 T=[r for r in csvrows('v4_timing_paired.csv') if int(r['total']) and not int(r['old8'])];ratio=[float(r['full_B_total_ms'])/float(r['full_C_total_ms']) for r in T];assert len(T)==243 and tot(T,'total')==(216735123,) and sum(v>1 for v in ratio)==220
 assert round(statistics.median(ratio),3)==1.116;print('Shared direct / batch, median:',statistics.median(ratio),'time saving:',1-1/statistics.median(ratio))
 assert sum(z['slot_values'] for z in j('v4_full_exhaustive.json')['summary'] if z['group']=='all')==79672
 Y=[j('v4_pixel4x5_full.json'),j('v4_pixel_full.json')];assert [sum(r[k] for r in Y) for k in ('worlds','compared','values','local_misses')]==[44296,49008,1359332,9769]
 verify_more()
 print('All verification checks passed.')


def verify_more():
 A=csvrows('v4_ablation_cases.csv'); summary=csvrows('v4_ablation_summary.csv')
 for mode in ['strict','outer']:
  for key in ('old8','original','main','original_all','all','transfer','confirm'):
   g=[r for r in A if r['mode']==mode and {'old8':r['old8']=='1','original':r['old8']=='0' and r['group']=='original','main':r['old8']=='0','original_all':r['group']=='original','all':True}.get(key,r['group']==key)]
   row=next(r for r in summary if r['mode']==mode and r['group']==key);assert len(g)==int(row['tasks'])
   for k in 'total upper lower separate same ends inside_only fixed point'.split():assert sum(int(r[k]) for r in g)==int(row[k]),(mode,key,k)
  assert sum(int(r['same'])==0 for r in g)==13 and len(g)==50
 assert len(csvrows('v4_direct_spots.csv'))==1668
 # Cross-dataset Table 3 checks (development + transfer)
 LD=[r for r in csvrows('v2_local_decisions.csv') if r['scan'] in ('sweep_all','joint_public')]
 assert len(LD)==203
 assert Counter((r['scan'],r['dataset'],r['after']) for r in LD)=={
  ('sweep_all','pap','proved'):1,('sweep_all','pap','endpoint'):10,('sweep_all','pap','interior'):11,('sweep_all','pap','open'):5,
  ('sweep_all','riga','proved'):1,('sweep_all','riga','endpoint'):7,('sweep_all','riga','interior'):4,('sweep_all','riga','open'):2,
  ('sweep_all','ima','proved'):14,('sweep_all','ima','endpoint'):15,('sweep_all','ima','interior'):9,('sweep_all','ima','open'):20,
  ('joint_public','pap','endpoint'):35,('joint_public','pap','interior'):24,('joint_public','pap','open'):18,
  ('joint_public','ima','proved'):12,('joint_public','ima','endpoint'):6,('joint_public','ima','interior'):4,('joint_public','ima','open'):5,
 }
 assert all(bool(r['witness']) and int(r['relaxed_endpoints'])==0 for r in LD if r['after']=='interior')
 assert all(int(r['relaxed_possible'])==0 for r in LD if r['after']=='open')
 # Real Chaksu expert geometry screen & fixed-certificate confirmation audit
 EG=j('chaksu_expert_geometry.json')
 assert (EG['disc']['all_topo_and_geom_pass'],EG['disc']['all_total'])==(4177,6100)
 assert (EG['cup']['all_topo_and_geom_pass'],EG['cup']['all_total'])==(4958,6100)
 assert (EG['disc']['e12_topo_and_geom_pass'],EG['cup']['e12_topo_and_geom_pass'])==(390,507)
 FX=j('chaksu_fixed_audit.json')
 assert FX['counts']=={'endpoint':63,'equal':33} and len(FX['rows'])==96
 # Absolute timing checks on the 243 non-pilot releases
 T243=[r for r in csvrows('v4_timing_paired.csv') if int(r['total']) and not int(r['old8'])]
 assert round(statistics.median(float(r['full_C_total_ms']) for r in T243),1)==140.6
 assert round(statistics.median(float(r['full_B_total_ms']) for r in T243),1)==170.7
 assert round(statistics.median(float(r['full_C_total_ms']) for r in T243 if r['group']=='confirm'),1)==303.6
 Y=csvrows('v3_confirm_cases.csv');Z=csvrows('v4_final_candidate_cases.csv')
 for k,name,val in [('target','disc',(54,54,18,11,3,4)),('target','cup',(54,42,32,13,10,9)),('tier','0',(36,32,9,4,1,4)),('tier','1',(36,32,21,9,6,6)),('tier','2',(36,32,20,11,6,3))]:
  y=[r for r in Y if r[k]==name];z=[r for r in Z if r[k]==name];t=(len(y),sum(r['status']=='stable' for r in y),len(z),*[sum(r['status']==a for r in z) for a in ('endpoint','interior','open')]);assert val==t,(name,val,t)
 assert len(set((r['model_a'],r['model_b']) for r in Z if r['status']=='interior'))==6
 for tier,expected in enumerate(((2094,2094,4),(7395,32,0),(9957,0,0))):
  rr=[r for r in Y if r['tier']==str(tier) and r['expert_attempts']];assert tot(rr,'expert_attempts','expert_eligible','actual')==expected
 assert all(int(r['outer'])==0 for r in Y if r['classification']=='open')
 for task,expect in [('33',(151,157,1812408,79,67,67,0)),('79',(105,114,1230231,9,3,1,0))]:
  row=next(r for r in Z if r['task']==task);assert tot([row],'K','J','all','both_separately','same','realizable','endpoint')==expect
 assert [tot([r],'records','nontrivial','interior','actual','actual_interior') for r in csvrows('v3_external_sensitivity.csv')]==[(305,50,13,4,0),(304,55,11,5,0),(304,55,14,5,1),(302,54,19,5,2)]
 q=[r for r in csvrows('v4_full_policy_pairs.csv') if r['group']=='confirm' and r['status']=='stable'];assert tot(q,'fixed0','fixed1','fixed2','extra_summary1','extra_summary2')==(5651,4712,2895,9760,19520)
 G=csvrows('v2_grid_full_results.csv');P1=csvrows('v3_timing_paired.csv');e=j('v3_timing_independent.json');assert (e['files'],e['unique'],e['identical_per_problem'])==(744,124,True)
 for name,tag,count,hits,wins,ratio,grids in [('original','sweep_all',99,56,47,1.0085,(32,47,51)),('transfer','joint_public',104,68,60,.9870,(41,55,65))]:
  r=[x for x in P1 if x['group']==name];assert len(r)==count
  assert all(x['interval_hits']==x['bisect_hits'] and x['interval_hits'] in ('0','3') for x in r)
  assert tot(r,'interval_hits','interval_timeouts','bisect_timeouts','win')==(3*hits,0,0,wins)
  assert round(statistics.median(float(x['interval_seconds'])/float(x['bisect_seconds']) for x in r),4)==ratio
  assert tuple(int(next(x['baseline'] for x in G if x['tag']==tag and int(x['k'])==k and x['omit_pilot']=='0'))for k in (2,17,129))==grids
 review=list(map(json.loads,(P/'v3_confirm_review.jsonl').read_text().splitlines()))
 assert len(review)==108 and Counter(r[k] for r in review if r['status']=='stable' for k in ['fixed','joint'])=={'primary':79,'propagation':86,'repeat_integer':27}
 assert len(j('v3_confirm_predictions.json')['checkpoints'])==48 and j('v3_confirm_input.json')['passed']
 q=next(r for r in csvrows('v3_camera_models.csv') if r['camera']=='Bosch' and r['target']=='cup' and r['model']=='unet');assert (int(q['entries']),int(q['empty']),round(float(q['mean']),3))==(41,6,.454)
 U=next(r for r in csvrows('v3_external_model_sensitivity.csv') if r['group']=='confirm' and r['scope']=='omit_unet');assert tot([U],'settings','interior','strict_interior')==(54,7,6)
 C=next(r for r in csvrows('v3_shape_summary.csv') if r['group']==r['subset']=='all');assert tot([C],'old_interior','strict_interior')==(36,31)
 Z=[r for r in csvrows('v2_paired_selection.csv') if int(r['joint_size'])>int(r['primary'])];assert len(Z)==99 and [sum(r[k]=='interior' for r in Z) for k in ('fixed_state','joint_state')]==[1,24]
 T=[r for r in csvrows('v4_timing_paired.csv') if int(r['total']) and not int(r['old8'])];assert tot(T,'sampled')==(2607740,)
 assert [round(statistics.median(float(r['sample_'+k+'_over_C_total'])for r in T),n) for k,n in [('A',2),('B',3)]]==[6.98,1.015]
 for r in csvrows('v4_ablation_cases.csv'):
  assert int(r['neither'])==int(r['total'])-int(r['upper'])-int(r['lower'])+int(r['separate'])
  assert int(r['same'])+int(r['different_value_only'])==int(r['separate'])
  assert int(r['inside_only'])+int(r['ends'])==int(r['same'])
 print('Verified Tables 2-7, cross-dataset summaries, expert geometry calibration, fixed-certificate audit, and timing.')
if __name__=='__main__':main()

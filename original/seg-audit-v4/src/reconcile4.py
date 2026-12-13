from common4 import *
summary=[];pub=[]
for label in ('pixel4x5','pixel'):
 rows=readcsv(O/f'{label}_public_states.csv');counts=Counter()
 for x in rows:
  m=int(x['m']);a=int(x['min_J']);b=int(x['max_J']);flag='constant_optimal' if a==m else 'optimum_depends' if b==m else 'always_shorter';how='endpoint' if int(x['endpoints']) else 'interior' if int(x['local']) else 'miss';counts[flag,how]+=1
 for flag in ('constant_optimal','optimum_depends','always_shorter'):
  row=dict(example=label,public_status=flag,**{k:counts[flag,k] for k in ('endpoint','interior','miss')});row['n']=sum(row[k] for k in ('endpoint','interior','miss'));summary.append(row)
prior=load(O/'lattice_proof.json');rem={(q['task'],*q['drop'],q['add']) for q in prior['proofs'] if q['excluded']};orig=readcsv(O/'full_witness_check.csv');wrt=defaultdict(Counter)
for r in orig:
 task,i,j,h=[int(r[k]) for k in ['task','drop','drop2','add']];key=task,i,j,h;status=r['status']
 if status=='unverified':assert key in rem;rem.remove(key);status='integer_gap'
 if status=='verified':status='endpoint' if r['ends']=='1' else 'interior'
 wrt[task][status]+=1
assert not rem
v3={int(z['task']):z for z in readcsv(V/'results/confirm_cases.csv')};raw={int(r['name'].split('-')[1]):r['strict'] for r in lines(O/'full_ablation.jsonl') if r['name'].startswith('confirm-')}
for task,z in sorted(raw.items()):
 cnt=wrt[task];state='endpoint' if cnt['endpoint'] else 'interior' if cnt['interior'] else 'open';src=v3[task];assert state==src['classification'] and sum(cnt.values())==z['separate'];assert z['same']==cnt['endpoint']+cnt['interior']+cnt['integer_gap'];assert z['ends']==cnt['endpoint']
 pub.append(dict(task=task,tier=src['tier'],target=src['target'],model_a=src['model_a'],model_b=src['model_b'],margin_milli=src['margin'],K=src['b'],J=src['joint_lb'],all=z['total'],both_separately=z['separate'],conflict=cnt['excluded'],same=z['same'],integer_gap=cnt['integer_gap'],endpoint=cnt['endpoint'],inside_only=cnt['interior'],realizable=cnt['interior']+cnt['endpoint'],status=state))
assert len(pub)==50;writecsv(O/'world_strata.csv',summary);writecsv(O/'final_candidate_cases.csv',pub);print(summary);print(Counter(r['status'] for r in pub));print([r for r in pub if r['integer_gap'] or r['task']==33]);print({k:sum(x[k] for x in pub) for k in ['all','both_separately','conflict','same','integer_gap','endpoint','inside_only','realizable']})

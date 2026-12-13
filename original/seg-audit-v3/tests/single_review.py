"""Independent geometry and source replay, single-eye addition."""
import sys, pathlib, csv
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from spatial_review import V,O,checkpair,sha,load,scores,np,json
from public_geometry import eye

def review(g):
 f=O/f'{g}_spatial.jsonl';assert load(f.with_suffix('.json'))['sha256']==sha(f);r0=[json.loads(z)for z in f.read_text(encoding='utf-8').splitlines()];lim=load(O/'geometry_limits.json');names=['unet','resunet','fpn','atrous'];pred=np.load(V/'data'/f'{g}_pred.npy',mmap_mode='r');ini=np.load(V/'data'/f'{g}_initial.npy',mmap_mode='r');assert np.array_equal(ini,np.load(V/'data'/f'{g}_side.npy',mmap_mode='r')[:,0]);checks=0;table=[]
 with (O/f'{g}_cases.csv').open(encoding='utf-8-sig')as fp:cases={int(v['task']):v for v in csv.DictReader(fp) if v['main']=='1'}
 assert len(cases)==len(r0) and set(cases)=={r['task']for r in r0}
 for r in r0:
  old=cases[r['task']];assert old['packet']==r['source'] and old['classification']==r['before'] and int(old['outer_ends'])==r['outer_endpoints'];t=int(r['target']=='cup');row={k:r[k]for k in ('group','task','model_a','model_b','target','tier','margin','before','slots','tried')};row['templates']=sum(z['templates']for z in r['counts']);row['eligible']=sum(z['accepted']for z in r['counts']);assert row['templates']==256*row['tried']
  for label in ['main','strict']:
   cert=r['cert'].get(label);row[label]=int(bool(cert));row[label+'_interior']=int(bool(cert and r['outer_endpoints']==0));row[label+'_slot']=None;row[label+'_same']=0;row[label+'_packet']=''
   if not cert:continue
   dst=V/cert['packet'];ys=dst.with_suffix('.shape.npz');assert sha(dst)==cert['sha256']and sha(ys)==cert['mask_sha256'];i,z,A,dr=checkpair(V/r['source'],dst);assert i==cert['added']and dr==cert['dropped'];u,v=[np.unpackbits(pred[i,names.index(r[k]),t],axis=-1)for k in ['model_a','model_b']];s=np.unpackbits(ini[i,t],axis=-1);y=np.unpackbits(np.load(ys)['Y'],axis=-1).astype(bool);codes=u+2*v+4*s;assert np.array_equal(np.bincount(codes.flatten(),minlength=8),A[0]);assert np.array_equal(np.bincount(codes[y],minlength=8),z[0]);metrics=scores(s.astype(bool),y);c=lim[t][label];assert np.allclose(metrics,cert['metrics'],atol=2e-6,rtol=1e-6) and metrics[0]>=c[0]-1.e-8 and metrics[1]<=c[1]+1e-7 and c[2]<=metrics[2]<=c[3] and metrics[3]<=max(metrics[4],c[4])+1.e-6;assert np.array_equal(y,s)==bool(cert['same']);row[label+'_same']=int(cert['same']);row[label+'_slot']=i;row[label+'_packet']=cert['packet'];checks+=1
   if row[label+'_interior']:
    with np.load(dst)as pack:
     _,a,b,real=eye(tuple(A[0].tolist()),tuple(z[0].tolist()),int(pack['area'][i,0]),int(pack['overlap'][i,0]));assert a<real<b
  table.append(row)
 out=dict(passed=True,n=len(table),checked=checks,templates=sum(z['templates']for z in table),tried=sum(z['tried']for z in table),old_interior=sum(z['before']=='interior' for z in table),eligible=sum(z['eligible']for z in table));assert out['tried']>0
 for k in ('main','strict'):
  rs=[z for z in table if z[k+'_interior']];out[k]=dict(total=sum(z[k]for z in table),interior=len(rs),identical=sum(z[k+'_same'] for z in rs),different_rows=len(set(z[k+'_slot']for z in rs)),pairs=len({(z['model_a'],z['model_b'])for z in rs}),disc=sum(z['target']=='disc'for z in rs),cup=sum(z['target']=='cup'for z in rs),new_interior=sum(z['before']!='interior'for z in rs))
 with (O/f'{g}_spatial_summary.csv').open('x',encoding='utf-8-sig',newline='')as fp:
  w=csv.DictWriter(fp,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 with (O/f'{g}_spatial_review.json').open('x')as fp:json.dump(out,fp,indent=2)
 print(out)
if __name__=='__main__':review(sys.argv[1])

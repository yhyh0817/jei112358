"""Frozen PAPILA inference. Prediction step has no test labels as input."""
from core3 import *
NAMES=('unet','resunet','fpn','atrous')
def predict(group):
 import torch
 from fit import tensor_predict,Net,heat_guard
 os.environ['AUDIT_COOL']='1';meta=load(O/f'{group}_inventory.json');assert meta['n'] in (31,305)
 assert (O/f'{group}_audit.json').exists() and load(O/f'{group}_audit.json')['passed'];x=np.load(D/f'{group}_x.npy');n=len(x);assert n==meta['matched_images'];X=torch.as_tensor(x,device='cuda').permute(0,3,1,2).contiguous();outputs=[];tic=time.perf_counter();files={}
 for name in NAMES:
  total=np.zeros((n,2,320,320),np.float32);net=Net(name,2).to('cuda',memory_format=torch.channels_last);net.eval()
  for fold,seed in itertools.product(range(4),(17,43,89)):
   check(30);heat_guard('external');stem=f'pap_{name}_{seed}_{fold}';path=R/f'results/models/{stem}.pt';digest=sha(path);assert digest==load(R/f'logs/{stem}.json')['checkpoint_sha256'];files[stem]=digest;net.load_state_dict(torch.load(path,weights_only=True,map_location='cuda'))
   with torch.inference_mode():
    for i in range(0,n,12):total[i:i+12]+=tensor_predict(net,X[i:i+12])
  assert np.isfinite(total).all() and total.min()>=0 and total.max()<=12;outputs.append(np.packbits(total/12>=.5,axis=-1));print(group,name,round(time.perf_counter()-tic,1))
 f=D/f'{group}_pred.npy';np.save(f,np.stack(outputs,axis=1));save(O/f'{group}_predictions.json',dict(sha256=sha(f),checkpoints=files,seconds=time.perf_counter()-tic,device=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated(),at=now()))

def make(group):
 from public_geometry import eye
 pred=D/f'{group}_pred.npy';assert sha(pred)==load(O/f'{group}_predictions.json')['sha256'];X=np.unpackbits(np.load(pred),axis=-1).astype(bool);m=np.load(D/f'{group}_y.npy');n=len(X);Y=np.unpackbits(m[:,:2],axis=-1).astype(bool);initial=nom(n);base=Y[np.arange(n),initial];sec=Y[np.arange(n),1-initial];scores=[];arrays=[];dcs={}
 for t,name in enumerate(['disc','cup']):
  for k,model in enumerate(NAMES):
   x=X[:,k,t];y=Y[:,:,t];a=x.sum((1,2));h=y.sum((2,3));z=(2*(y&x[:,None]).sum((2,3)))/(a[:,None]+h);dcs[t,k]=z
   scores.append(dict(group=group,target=name,model=model,n=n,expert1=z[:,0].mean(),expert2=z[:,1].mean(),avg=z.mean(),empty=int((a==0).sum()),warn=int(z.mean()<.5 or (a==0).mean()>.1)))
  for a,b in itertools.combinations(range(4),2):
   bank=np.stack([hist(code(X[j,a,t],X[j,b,t],base[j,t]),sec[j,t]) for j in range(n)])[:,None];arrays.append(bank)
   for j in range(n):
    L=bank[j,0];r=eye(tuple(L.sum(0).tolist()),tuple(L[1].tolist()),-1,-1);values=dcs[t,a][j]-dcs[t,b][j];assert abs(float(r[0])-values[initial[j]])<1.e-12 and abs(float(r[3])-values[1-initial[j]])<1.e-12
 raw=D/f'{group}_raw.npy';side=D/f'{group}_side.npy';np.save(raw,np.stack(arrays));np.save(side,np.concatenate([np.packbits(base,axis=-1)[:,None],m[:,2:]],axis=1));writecsv(O/f'{group}_models.csv',scores);res=dict(n=n,passed=True,raw=sha(raw),side=sha(side),checks=24*n,warnings=sum(r['warn'] for r in scores));save(O/f'{group}_input.json',res);print(res)
if __name__=='__main__':
 group,stage=sys.argv[1:];keepawake();assert group=='forus' or load(O/'forus_pass.json')['passed'];freeze('inference',[Path(__file__),V/'src/core3.py',R/'src/fit.py',R/'src/nets.py',R/'tests/public_geometry.py']);{'predict':predict,'prepare':make}[stage](group)


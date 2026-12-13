"""20-epoch IMA++ extension. Only train annotations are loaded in this process."""
from pathlib import Path
import hashlib,datetime,time,json,sys,itertools
import numpy as np,torch
from torch.nn import functional as F
from fit import Net,KINDS,SEEDS,DEVICE,heat_guard,checktime,criterion,tensor_predict

def aug(x,y,g):
    n=len(x);u=torch.rand((n,12),device=x.device,generator=g)*2-1
    a=.38*u[:,0];scale=1+.15*u[:,1];c=scale*a.cos();s=scale*a.sin();h=torch.where(u[:,2]<0,-1.,1.);v=torch.where(u[:,3]<0,-1.,1.)
    theta=torch.stack((h*c,-v*s,.1*u[:,4],h*s,v*c,.1*u[:,5]),1).view(n,2,3)
    grid=F.affine_grid(theta,x.shape,align_corners=False)
    x=F.grid_sample(x.float()/255,grid,padding_mode='reflection',align_corners=False)
    y=F.grid_sample(y.float(),grid,padding_mode='zeros',align_corners=False)
    x=x*(1+.17*u[:,6:7,None,None]+.07*u[:,7:10,None,None])+.07*u[:,10:11,None,None]
    return ((x.clamp(0,1)-.4)/.25).contiguous(memory_format=torch.channels_last),y

def training(kind,seed,train,labels,held,ids):
    run=f'ima_{kind}_{seed}';ck=Path('results/models')/(run+'.pt');pr=Path('results/predictions')/(run+'.npz');log=Path('logs')/(run+'.json')
    if all(x.exists() for x in (pr,ck,log)):
        assert hashlib.sha256(ck.read_bytes()).hexdigest()==json.loads(log.read_bytes())['checkpoint_sha256'];return
    start=time.perf_counter();print(datetime.datetime.now().isoformat(),run,'start',len(train));torch.manual_seed(seed)
    g=torch.Generator(device=DEVICE).manual_seed(seed+781);rng=np.random.default_rng(seed+781)
    model=Net(kind,1).to(DEVICE,memory_format=torch.channels_last);count=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001,fused=DEVICE=='cuda');sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.00005)
    w=torch.tensor([2.],device=DEVICE)[:,None,None];bs=32;hist=[]
    for ep in range(20):
        checktime();heat_guard(run);model.train();order=rng.permutation(len(train));losses=[]
        for i in range(0,len(train),bs):
            if i%512==0:heat_guard(run)
            j=torch.as_tensor(order[i:i+bs],device=DEVICE);x,y=aug(train[j],labels[j],g);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE,dtype=torch.bfloat16,enabled=DEVICE=='cuda'):z=model(x)
            loss=criterion(z,y,w)*.5;loss.backward();opt.step();losses.append(loss.detach())
        v=torch.stack(losses).mean().item();assert np.isfinite(v);hist.append((ep+1,v,opt.param_groups[0]['lr'],time.perf_counter()-start));sched.step()
        if not ep or (ep+1)%4==0:print(run,ep+1,round(v,5),round(hist[-1][-1],1),'s')
    model.eval();tmp=ck.with_suffix('.tmp');torch.save(model.state_dict(),tmp);tmp.replace(ck)
    with torch.inference_mode():
        preds=[]
        for i in range(0,len(held),bs):
            if i%512==0:heat_guard(run)
            preds.append(tensor_predict(model,held[i:i+bs])[:,0])
    probs=np.concatenate(preds);assert probs.shape==(len(ids),160,160) and np.isfinite(probs).all();tmp=pr.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,ids=ids,probs=probs)
    tmp.replace(pr);info=dict(task='ima',kind=kind,seed=seed,fold=0,n=len(train),parameters=count,device=DEVICE,training=hist,duration=time.perf_counter()-start,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9 if DEVICE=='cuda' else 0,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),prediction_sha256=hashlib.sha256(pr.read_bytes()).hexdigest());log.write_text(json.dumps(info,indent=2));print('done',run,count,round(info['duration'],2),info['peak_gpu_gb'])

def main():
    def rgb(z):return torch.as_tensor(z['x'],device=DEVICE).permute(0,3,1,2).contiguous()
    with np.load('cache/ima/train.npz') as z:
        train=rgb(z);labels=torch.as_tensor(z['y'],device=DEVICE)[:,None];trainids=z['ids'];assert len(train)==len(labels)==2048 and (z['meta'][:,1]=='T1').all() and (z['meta'][:,2]=='S1').all()
    with np.load('cache/ima/test.npz') as z:
        ids=z['ids'];assert not set(ids)&set(trainids);held=rgb(z)
    assert ids.tolist()==Path('protocol/ima_test.txt').read_text().splitlines() and trainids.tolist()==Path('protocol/ima_train.txt').read_text().splitlines()
    for seed,kind in itertools.product(SEEDS,KINDS):checktime();training(kind,seed,train,labels,held,ids)
if __name__=='__main__':
    if '--smoke' in sys.argv:
        x,y=aug(torch.ones(3,3,160,160),torch.ones(3,1,160,160),torch.Generator().manual_seed(43));z=Net('fpn',1)(x);loss=criterion(z,y,torch.tensor([2.])[:,None,None])*.5;loss.backward();assert torch.isfinite(loss);print('PASS CPU augmentation and one backward',x.shape,y.shape,float(loss.detach()))
    else:main()

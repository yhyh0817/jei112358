import os,time,itertools,datetime,json,sys,hashlib
from pathlib import Path
import numpy as np,cv2,torch
from torch.nn import functional as F
from nets import Net,KINDS,SEEDS
from thermal import heat_guard
cv2.setNumThreads(1);torch.set_num_threads(2)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
DEADLINE=os.environ.get('RESEARCH_DEADLINE')

def checktime():
    if DEADLINE and time.time()>=datetime.datetime.fromisoformat(DEADLINE).timestamp():raise TimeoutError('research deadline')

def load(task):
    if task=='bsds':
        z=np.load('cache/bsds/train.npz');xs=z['x'];ys=z['y'];split=np.full(len(xs),-1);ids=np.array(Path('protocol/bsds_test.txt').read_text().splitlines());tsts=[np.load('cache/bsds/'+k+'.npz')['x'] for k in ids]
        assert not set(ids)&set(z['ids']);assert len(tsts)==100
    else:
        z=np.load('cache/pap/all.npz');xs=z['x'];ys=z['y'].mean(1,dtype=np.float32);split=z['fold'];ids=z['ids'];tsts=None
        assert all(len(set(split[np.char.startswith(ids,k[:6])]))==1 for k in ids)
    x=torch.as_tensor(xs,device=DEVICE).permute(0,3,1,2).contiguous();y=torch.as_tensor(ys,device=DEVICE).permute(0,3,1,2).contiguous()
    return x,y,split,ids,tsts

def augment(x,y,task,gen):
    # input is NCHW. All augmentation parameters independent of the response.
    n=len(x);edge=task=='bsds';side=256 if edge else 320
    U=torch.rand((n,12),device=DEVICE,generator=gen)*2-1
    a=U[:,0]*(.16 if edge else .38);s=(1+U[:,1]*(.08 if edge else .15));cos=a.cos()*s;sin=a.sin()*s
    fx=U[:,2].sign();fy=U[:,3].sign() if edge else torch.ones_like(fx)
    xfac=side/x.shape[3];yfac=side/x.shape[2];sx=1-xfac if edge else .10;sy=1-yfac if edge else .10
    theta=torch.stack([cos*fx*xfac,-sin*fy*xfac,U[:,4]*sx,sin*fx*yfac,cos*fy*yfac,U[:,5]*sy],dim=1).reshape(n,2,3)
    grid=F.affine_grid(theta,[n,3,side,side],align_corners=False)
    x=F.grid_sample(x.float()/255,grid,align_corners=False,padding_mode='reflection');y=F.grid_sample(y,grid,align_corners=False,padding_mode='zeros')
    x=x*(1+.17*U[:,6:7,None,None]+.07*U[:,7:10,None,None])+.07*U[:,10:11,None,None]
    return ((x.clamp(0,1)-.4)/.25).contiguous(memory_format=torch.channels_last),y

def criterion(logits,target,w):
    z=logits.float();p=z.sigmoid();inter=(p*target).sum((2,3));den=(p+target).sum((2,3));d=1-((2*inter+1)/(den+1)).mean()
    return F.binary_cross_entropy_with_logits(z,target,pos_weight=w)+d

def tensor_predict(net,v):
    h,w=v.shape[-2:];v=F.pad(v,(0,(-w)%16,0,(-h)%16),mode='reflect')
    xx=((v.float()/255-.4)/.25).contiguous(memory_format=torch.channels_last)
    return net(xx).sigmoid()[:,:,:h,:w].cpu().numpy().astype(np.float16)

def fit(task,kind,seed,fold,z):
    checktime();x,y,split,ids,tst=z;edge=task=='bsds';run=f'{task}_{kind}_{seed}_{fold}';ck=Path('results/models')/(run+'.pt');pr=Path('results/predictions')/(run+'.npz')
    if ck.exists() and pr.exists():return
    tr=np.flatnonzero(split!=fold);te=np.flatnonzero(split==fold);n=len(tr);assert n==(200 if edge else 366)
    print(datetime.datetime.now().isoformat(),run,'start',n);start=time.perf_counter();torch.manual_seed(seed+1000*fold);gen=torch.Generator(device=DEVICE).manual_seed(seed+1000*fold+781);rng=np.random.default_rng(seed+1000*fold+781)
    net=Net(kind,1 if edge else 2).to(DEVICE,memory_format=torch.channels_last);count=sum(p.numel() for p in net.parameters());epochs=30 if edge else 36;bs=10 if edge else 12
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001,fused=DEVICE=='cuda');sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00005)
    wt=torch.tensor(([8.] if edge else [2.,5.]),device=DEVICE)[:,None,None];hist=[]
    for ep in range(epochs):
        checktime();heat_guard(run);net.train();order=rng.permutation(tr);losses=[]
        for i in range(0,n,bs):
            idx=torch.as_tensor(order[i:i+bs],device=DEVICE);xa,ya=augment(x[idx],y[idx],task,gen);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE,dtype=torch.bfloat16,enabled=DEVICE=='cuda'): logits=net(xa)
            loss=criterion(logits,ya,wt);loss.backward();opt.step();losses.append(loss.detach())
        avg=torch.stack(losses).mean().item();assert np.isfinite(avg);hist.append((ep+1,avg,opt.param_groups[0]['lr'],time.perf_counter()-start));sched.step()
        if ep==0 or (ep+1)%5==0 or ep+1==epochs:print(run,ep+1,round(avg,5),round(hist[-1][-1],1),'s')
    net.eval();tmp=ck.with_suffix('.tmp');torch.save(net.state_dict(),tmp);tmp.replace(ck)
    with torch.inference_mode():
        if edge:
            data={k:tensor_predict(net,torch.as_tensor(xx,device=DEVICE).permute(2,0,1)[None])[0,0] for k,xx in zip(ids,tst)}
        else:
            data=dict(ids=ids[te],probs=np.concatenate([tensor_predict(net,x[te[i:i+bs]]) for i in range(0,len(te),bs)]))
    tmp=pr.with_suffix('.tmp');
    with tmp.open('wb') as f:np.savez(f,**data)
    tmp.replace(pr)
    info=dict(task=task,kind=kind,seed=seed,fold=fold,n=n,parameters=count,device=DEVICE,training=hist,duration=time.perf_counter()-start,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9 if DEVICE=='cuda' else 0,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
    Path('logs/'+run+'.json').write_text(json.dumps(info,indent=2));print('done',run,count,round(info['duration'],1),info['peak_gpu_gb'])

def main(task):
    z=load(task)
    for seed,kind,fold in itertools.product(SEEDS,KINDS,range(1 if task=='bsds' else 4)):fit(task,kind,seed,fold,z)
if __name__=='__main__':
    for task in sys.argv[1:]:main(task)


"""Frozen ImageNet encoders and matched readout training. Separate supplementary results."""
import hashlib,sys,time,itertools,datetime,json,os,gc
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fit import criterion,SEEDS,DEVICE,checktime
from thermal import heat_guard
from common import dump
from probe_sources import manifest
from pipeline import ready

PROBES=('rn18','swin');BASE=dict(rn18=64,swin=96)
CONFIG={'bsds':(30,8,[8.]),'pap':(36,12,[2.,5.]),'ima':(20,32,[2.])}

def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def paths(task,kind,seed,fold):
    name=f'probe_{task}_{kind}_{seed}_{fold}'
    return name,Path('results/models')/(name+'.pt'),Path('results/predictions')/(name+'.npz'),Path('logs')/(name+'.json')

class Features(nn.Module):
    def __init__(self,kind,pretrained=True):
        super().__init__()
        from torchvision import models
        model=(models.resnet18 if kind=='rn18' else models.swin_t)(weights=None);self.kind=kind
        if pretrained:
            meta=json.loads(manifest.read_text())[kind];f=Path(meta['path']);self.source=meta['sha256'];assert f.stat().st_size==meta['size'] and self.source==digest(f)
            model.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
        if kind=='rn18':
            self.parts=nn.ModuleList([nn.Sequential(model.conv1,model.bn1,model.relu,model.maxpool,model.layer1),model.layer2,model.layer3,model.layer4])
        else:self.parts=nn.ModuleList([model.features[i:i+2]for i in range(0,8,2)])
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None]);self.eval();self.requires_grad_(False)
    def forward(self,x,task):
        assert not self.training
        x=x.permute(0,3,1,2).float()/255.
        if task=='ima':x=F.interpolate(x,size=(224,224),mode='bilinear',align_corners=False)
        h,w=x.shape[2:];x=F.pad(x,(0,(-w)%32,0,(-h)%32),mode='reflect');x=(x-self.mean)/self.std;out=[]
        for k,layer in enumerate(self.parts):
            x=layer(x);a=x.permute(0,3,1,2) if self.kind=='swin' else x;assert a.shape[1]==BASE[self.kind]*2**k;out.append(a.contiguous(memory_format=torch.channels_last))
        return out

class Head(nn.Module):
    def __init__(self,kind,nout):
        super().__init__()
        def block(c,k):return nn.Sequential(nn.Conv2d(c,32,k,padding=k//2,bias=False),nn.GroupNorm(8,32),nn.GELU())
        self.lateral=nn.ModuleList([block(BASE[kind]*2**i,1)for i in range(4)])
        self.output=nn.Sequential(block(128,3),nn.Conv2d(32,nout,1))
    def forward(self,x,size):
        maps=[]
        for k,layer in enumerate(self.lateral):
            z=layer(x[k]);maps.append(F.interpolate(z,size=x[0].shape[-2:],mode='bilinear',align_corners=False) if k else z)
        return F.interpolate(self.output(torch.cat(maps,1)),size=size,mode='bilinear',align_corners=False)

class Bank:
    def __init__(self,net,task,group,images,ids):
        assert len(ids)==len(images);self.srcshape=tuple(images.shape[1:3]);self.size=(224,224) if task=='ima' else self.srcshape;self.size=tuple(k+(-k)%32 for k in self.size)
        d=Path('cache/probe')/(task+'_'+net.kind+'_'+group);d.mkdir(parents=True,exist_ok=True);meta=d/'ready.json';signature=dict(source=net.source,images=hashlib.sha256(images.tobytes()).hexdigest(),ids=hashlib.sha256(np.asarray(ids).astype('U').tobytes()).hexdigest(),shape=list(self.size),n=len(images))
        if not meta.exists():
            ts=time.monotonic();out=[]
            with torch.inference_mode():
                for pos in range(0,len(images),8):
                    if not pos%64:checktime();heat_guard('ima_probe_'+task+'_'+net.kind+'_'+group)
                    v=torch.from_numpy(images[pos:pos+8]).to(DEVICE);z=net(v,task)
                    for k,b in enumerate(z):
                        f=b.permute(0,2,3,1).to(torch.float16).cpu().numpy();assert np.isfinite(f).all()
                        if pos==0:out.append(np.lib.format.open_memmap(d/f'stage{k}.npy',mode='w+',dtype=np.float16,shape=(len(images),*f.shape[1:])))
                        out[k][pos:pos+len(f)]=f
                    if pos%512==0:print('features',d,pos,'of',len(images),round(time.monotonic()-ts,2))
            for b in out:b.flush()
            del out;dump(meta,signature);print('features done',d,len(images),round(time.monotonic()-ts,2))
        assert json.loads(meta.read_text())==signature
        self.arrays=[np.load(d/f'stage{k}.npy',mmap_mode='c')for k in range(4)];self.gpu=None
        for k,v in enumerate(self.arrays):assert v.shape==(len(ids),self.size[0]//(4<<k),self.size[1]//(4<<k),BASE[net.kind]*(1<<k))
    def preload(self):
        size=sum(a.nbytes for a in self.arrays)
        if DEVICE=='cuda' and torch.cuda.mem_get_info()[0]>size+2_000_000_000:
            self.gpu=[torch.from_numpy(a).to(DEVICE)for a in self.arrays];print('preload train features',round(size*1.e-9,3),'GB')
    def take(self,idx):
        if self.gpu is not None:
            x=torch.as_tensor(idx,device=DEVICE);return [a.index_select(0,x).float().permute(0,3,1,2)for a in self.gpu]
        return [torch.from_numpy(a[idx]).to(device=DEVICE,dtype=torch.float32).permute(0,3,1,2) for a in self.arrays]

def data(task,net):
    tests=[]
    if task=='pap':
        z=np.load('cache/pap/all.npz');y=z['y'].mean(1,dtype=np.float32).transpose(0,3,1,2);split=z['fold'];assert np.array_equal(split[::2],split[1::2]);ids=z['ids']
    else:
        z=np.load(f'cache/{task}/train.npz');y=z['y'];y=y[:,None]if task=='ima' else y.transpose(0,3,1,2);ids=z['ids'];split=np.full(len(y),-1)
        if task=='ima':
            other=np.load('cache/ima/test.npz');names=other['ids'];assert not set(ids)&set(names);tests.append((names,Bank(net,task,'test',other['x'],names)))
        else:
            names=Path('protocol/bsds_test.txt').read_text().splitlines();assert not set(ids)&set(names)
            groups={}
            for name in names:
                x=np.load(f'cache/bsds/{name}.npz')['x'];groups.setdefault(x.shape,[]).append((name,x))
            for k,sub in sorted(groups.items()):
                n=np.array([r[0]for r in sub]);x=np.stack([r[1]for r in sub]);tests.append((n,Bank(net,task,'test'+str(k[0]),x,n)))
    train=Bank(net,task,'train',z['x'],ids);return train,torch.as_tensor(y,dtype=torch.float32,device=DEVICE),split,ids,tests

def fit(task,kind,seed,fold,train,y,split,ids,tests,source):
    name,ck,pred,log=paths(task,kind,seed,fold);epochs,batch,wt=CONFIG[task];checktime()
    if ready(name,epochs):
        saved=json.loads(log.read_bytes());assert digest(pred)==saved['prediction_sha256'] and saved['encoder_sha256']==source;return
    tr=np.flatnonzero(split!=fold);te=np.flatnonzero(split==fold);assert len(tr)=={'pap':366,'bsds':200,'ima':2048}[task];begin=time.perf_counter();print(datetime.datetime.now().isoformat(),name,'start',len(tr));torch.manual_seed(seed+1000*fold);rng=np.random.default_rng(seed+1000*fold+781)
    model=Head(kind,len(wt)).to(device=DEVICE,memory_format=torch.channels_last);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001,fused=DEVICE=='cuda');sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00005);w=torch.tensor(wt,device=DEVICE)[:,None,None];hist=[]
    for ep in range(epochs):
        checktime();heat_guard('ima_'+name);order=rng.permutation(tr);losses=[];model.train()
        for pos in range(0,len(order),batch):
            if pos%512==0:heat_guard('ima_'+name)
            j=order[pos:pos+batch];feat=train.take(j);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE,dtype=torch.bfloat16,enabled=DEVICE=='cuda'):out=model(feat,train.srcshape)
            loss=criterion(out,y[torch.as_tensor(j,device=DEVICE)],w);loss.backward();opt.step();losses.append(loss.detach())
        avg=torch.stack(losses).mean().item();assert np.isfinite(avg);hist.append((ep+1,avg,opt.param_groups[0]['lr'],time.perf_counter()-begin));sched.step()
        if ep==0 or (ep+1)%10==0 or ep+1==epochs:print(name,ep+1,round(avg,6),round(hist[-1][-1],1))
    model.eval();tmp=ck.with_suffix('.tmp');torch.save(model.state_dict(),tmp);tmp.replace(ck);saved={}
    def inference(bank,ix):
        chunks=[]
        with torch.inference_mode():
            for pos in range(0,len(ix),batch):
                if not pos%512:heat_guard('ima_'+name)
                size=(160,160) if task=='ima' else bank.size;x=model(bank.take(ix[pos:pos+batch]),size).sigmoid();u,v=bank.srcshape;chunks.append(x[:,:,:u,:v].cpu().numpy().astype(np.float16))
        return np.concatenate(chunks)
    if task=='pap':saved.update(ids=ids[te],probs=inference(train,te));assert len(te)==122
    else:
        for testids,bank in tests:
            values=inference(bank,np.arange(len(testids)))[:,0]
            if task=='bsds':saved.update(zip(testids,values))
            else:saved.update(ids=testids,probs=values)
    assert (len(saved)==100 if task=='bsds' else np.isfinite(saved['probs']).all());tmp=pred.with_suffix('.tmp')
    with tmp.open('wb')as f:np.savez(f,**saved)
    tmp.replace(pred);count=sum(p.numel()for p in model.parameters());duration=time.perf_counter()-begin;dump(log,dict(task='probe_'+task,kind=kind,seed=seed,fold=fold,n=len(tr),parameters=count,training=hist,duration=duration,device=DEVICE,peak_gpu_gb=torch.cuda.max_memory_allocated()/1.e9 if DEVICE=='cuda' else 0,checkpoint_sha256=digest(ck),encoder_sha256=source,prediction_sha256=digest(pred)));print('done',name,count,round(duration,2))

def run(task,kind):
    folds=list(range(4 if task=='pap' else 1));epochs=CONFIG[task][0];args=list(itertools.product(SEEDS,folds))
    if all(ready(paths(task,kind,s,f)[0],epochs) for s,f in args):return
    if DEVICE=='cuda':torch.cuda.reset_peak_memory_stats()
    net=Features(kind).to(DEVICE);source=net.source;pack=data(task,net);del net;gc.collect();torch.cuda.empty_cache();pack[0].preload()
    for s,f in args:fit(task,kind,s,f,*pack,source)

def smoke():
    for kind in PROBES:
        net=Features(kind,False);head=Head(kind,2);start=time.perf_counter()
        for h,w,task in [(320,320,'pap'),(321,481,'bsds'),(160,160,'ima')]:
            x=torch.randint(0,256,(1,h,w,3),dtype=torch.uint8);features=net(x,task);out=head(features,(h,w));assert out.shape==(1,2,h,w) and torch.isfinite(out).all();out.mean().backward();assert not any(p.grad is not None for p in net.parameters());print('CPU shape/gradient',kind,task,[f.shape[-2:]for f in features],round(time.perf_counter()-start,2))
if __name__=='__main__':
    if sys.argv[1:]==['smoke']:smoke()
    else:
        for task in sys.argv[1:] or ['bsds','pap','ima']:
            for kind in PROBES:run(task,kind);gc.collect();torch.cuda.empty_cache()

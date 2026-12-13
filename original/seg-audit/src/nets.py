"""Small baseline models. No external code or weights."""
import torch
from torch import nn
import torch.nn.functional as F
KINDS=('unet','resunet','fpn','atrous'); SEEDS=(17,43,89)
def conv(i,o,k=3,d=1,act=True):
    a=[nn.Conv2d(i,o,k,padding=d*(k//2),dilation=d,bias=False),nn.BatchNorm2d(o)]
    if act:a.append(nn.SiLU(inplace=True))
    return nn.Sequential(*a)
class Block(nn.Module):
    def __init__(self,i,o,res=False):
        super().__init__();self.block=nn.Sequential(conv(i,o),conv(o,o,act=not res));self.res=res
        if res:self.proj=conv(i,o,1,act=False) if i!=o else nn.Identity()
    def forward(self,x):
        y=self.block(x)
        return F.silu(y+self.proj(x)) if self.res else y

def up(x,y):return F.interpolate(x,y.shape[-2:],mode='bilinear',align_corners=False)
class Net(nn.Module):
    def __init__(self,kind,out):
        super().__init__();assert kind in KINDS;self.kind=kind;res=kind=='resunet';c=[16,32,64,112,160];self.enc=nn.ModuleList(Block(i,o,res) for i,o in zip([3]+c,c))
        if kind in ('unet','resunet'):
            self.dec=nn.ModuleList(Block(i+o,o,res) for i,o in zip(c[:0:-1],c[-2::-1]));last=c[0]
        elif kind=='fpn':
            self.lat=nn.ModuleList(conv(i,32,1) for i in c[::-1]);self.smooth=nn.ModuleList(conv(32,32) for _ in range(4));last=16;self.refine=conv(32,last)
        else:
            self.asp=nn.ModuleList([conv(c[-1],48,1)]+[conv(c[-1],48,3,d) for d in (2,4,6)])
            self.mix=conv(192,64,1);self.skip=conv(c[1],24,1);self.decode=Block(88,48);self.refine=Block(64,24);last=24
        self.out=nn.Conv2d(last,out,1)
    def forward(self,x):
        v=[]
        for j,b in enumerate(self.enc):x=b(x if not j else F.max_pool2d(x,2));v.append(x)
        if self.kind in ('unet','resunet'):
            for b,e in zip(self.dec,v[-2::-1]):x=b(torch.cat([up(x,e),e],1))
        elif self.kind=='fpn':
            x=self.lat[0](x)
            for l,s,e in zip(self.lat[1:],self.smooth,v[-2::-1]):x=s(l(e)+up(x,e))
            x=self.refine(x)
        else:
            x=self.mix(torch.cat([b(x) for b in self.asp],1));x=self.decode(torch.cat([up(x,v[1]),self.skip(v[1])],1));x=self.refine(torch.cat([up(x,v[0]),v[0]],1))
        return self.out(x)

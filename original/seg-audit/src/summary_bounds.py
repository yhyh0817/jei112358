"""Exact conditional bounds for a single ordered pair under disclosed marginal counts."""
import numpy as np
from geometry import envelope

def inner(a,b,ab,r,ar,br,abr):
    return np.stack((ar-abr,br-abr,abr,r-ar-br+abr),-1)

def fill(take,cap,coef):
    assert (cap>=0).all() and np.all(take<=cap.sum(-1)) and (take>=0).all()
    ids=np.argsort(-coef,axis=-1,kind='stable');q=np.take_along_axis(cap,ids,axis=-1);w=np.take_along_axis(coef,ids,axis=-1)
    amount=np.minimum(q,np.maximum(0,take[...,None]-np.cumsum(q,axis=-1)+q));assert np.all(amount.sum(-1)==take)
    return np.sum(amount*w,axis=-1)

def area_bound(a,b,ab,h,pixels,summary=None):
    """max Dice(A,H)-Dice(B,H). h is observed area. summary is (R,AR,BR,ABR,HR) counts."""
    a,b,ab,h,pixels=np.broadcast_arrays(*[np.asarray(x,dtype=np.float64) for x in (a,b,ab,h,pixels)])
    ca=2/np.maximum(a+h,1.);cb=2/np.maximum(b+h,1.);coef=np.stack((ca,-cb,ca-cb,np.zeros_like(ca)),-1)
    const=((a+h)==0).astype(float)-((b+h)==0).astype(float)
    cap=np.stack((a-ab,b-ab,ab,pixels-a-b+ab),-1)
    if summary is None:return const+fill(h,cap,coef)
    r,ar,br,abr,hr=[np.broadcast_to(np.asarray(x,float),a.shape) for x in summary];inside=inner(a,b,ab,r,ar,br,abr)
    return const+fill(hr,inside,coef)+fill(h-hr,cap-inside,coef)

def both(a,b,ab,h,pixels,summary=None):
    swap=None if summary is None else (summary[0],summary[2],summary[1],summary[3],summary[4])
    top=area_bound(a,b,ab,h,pixels,summary);bot=-area_bound(b,a,ab,h,pixels,swap)
    assert np.all(top>=bot-1e-12);return bot,top

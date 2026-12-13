"""Reference-independent upper bound on max_G Dice(A,G)-Dice(B,G).
Uses unsmoothed Dice with Dice(empty,empty)=1. See Verma, arXiv:2611.00021.
Evaluate all cardinalities within A in small tests; vectorized four candidates for real masks.
"""
import numpy as np

def envelope(a,b,c):
    a,b,c=np.broadcast_arrays(*[np.asarray(z,dtype=float) for z in (a,b,c)]);d=a-c
    assert (np.minimum(a,b)>=c).all() and (c>=0).all()
    # For t>=d, f'=2a/(a+t)^2 - 2(b+d)/(b+t)^2.
    # The numerator after taking positive square roots is affine.
    x=np.sqrt(a);y=np.sqrt(b+d)
    root=np.divide(y*a-x*b,x-y,out=np.zeros_like(a),where=np.abs(x-y)>1e-14)
    def at(t):return 2*t/np.maximum(a+t,1)-2*np.maximum(0,t-d)/np.maximum(b+t,1)
    t=np.clip(np.floor(root),d,a);u=np.clip(np.ceil(root),d,a)
    best=np.maximum.reduce([at(d),at(a),at(t),at(u)])
    return np.where(a==0,(b!=0)*1.,np.clip(best,0,1))

def scores_from_counts(a,b,c):
    return np.divide(2.*c,a+b,out=np.ones(np.broadcast(a,b,c).shape),where=(a+b)>0)

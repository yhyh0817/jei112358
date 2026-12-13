"""Check external probe matrices from each original probability file and all endpoint witnesses."""
from pathlib import Path
from common import read,dump
from verify_panels import same,endpoint,verify_winner,conf
from scipy.ndimage import distance_transform_edt
import numpy as np,json,hashlib,time,sys
from score_bsds import edge,response
from probe_eval import EXTRA,SEEDS,MODELS,CONDS,file

def fields(arr):
    mean=np.add(np.add(arr[0],arr[1],dtype=np.float32),arr[2],dtype=np.float32)/3
    yield mean
    yield from arr

def raw_bsds():
    ref={k:dict(np.load('results/scores/probe_'+k+'.npz'))for k in ['color','gray']};n=0
    for k,z in ref.items():
        old=np.load(f'results/scores/bsds_{k}.npz');assert np.array_equal(z['values'][:,:,:,:4],old['values'][[0,3,4,5],:,:,:4],equal_nan=True)
    ff=[[file('bsds',m,s)for s in SEEDS] for m in EXTRA]
    for i,name in enumerate(ref['color']['ids']):
        a=dict(np.load('cache/bsds/'+name+'.npz'));shape=a['x'].shape[:2];xx=[]
        for row in ff:
            for h,p in enumerate(fields([f[name]for f in row])):
                e=edge(response(p.astype(np.float32)),shape,.04).astype(bool);xx.append((h,e,distance_transform_edt(~e)))
        for k,z in ref.items():
            for label,y in zip(a['r_'+k],a[k].astype(bool)):
                j=list(z['readers']).index(label);d=distance_transform_edt(~y)
                for idx,(h,e,dt) in enumerate(xx):
                    P=(d[e]<=3).mean();R=(dt[y]<=3).mean();score=2*P*R/(P+R)if P+R else 0.;same(score,z['values'][h,i,j,4+idx//4]);n+=1
        if i%25==0:print('edge recomputed',i)
    return n

def raw_pap():
    arrays=[np.load('results/scores/probe_'+k+'.npz')['values'] for k in ('disc','cup')];z=np.load('cache/pap/all.npz');y=z['y'].transpose(0,1,4,2,3)>0;n=0
    for f in range(4):
        ix=np.flatnonzero(z['fold']==f);assert np.all(ix[0::2]//2==ix[1::2]//2)
        for j,m in enumerate(EXTRA):
            arr=[]
            for s in SEEDS:
                with file('pap',m,s,f)as p:assert np.array_equal(p['ids'],z['ids'][ix]);arr.append(p['probs'])
            for h,P in enumerate(fields(arr)):
                v=conf(y[ix],P[:,None]>=.5)[0];w=v.reshape(-1,2,2,2).mean(1)
                for t in range(2):same(w[:,:,t],arrays[t][h,ix[::2]//2,:,4+j]);n+=w[:,:,t].size
    return n

def raw_ima():
    z=np.load('cache/ima/test.npz');probe=np.load('results/scores/probe_ima.npz');ids=z['ids'];meta=z['meta'];ix=z['item'];y=z['y']>0;mapping={}
    for k,(i,(r,t,l,f))in enumerate(zip(ix,meta)):
        if t in ('T1','T2'):
            key=ids[i],r;mapping[key]=min(mapping.get(key,('T9','',-1)),(t,f,k))
    names=probe['ids'];i,j=np.nonzero(np.isfinite(probe['values'][0,:,:,0]));g=np.array([mapping[names[h],probe['readers'][b]][-1]for h,b in zip(i,j)]);assert len(g)==1676;n=0
    for j0,m in enumerate(EXTRA):
        arr=[]
        for s in SEEDS:
            with file('ima',m,s)as p:assert np.array_equal(ids,p['ids']);arr.append(p['probs'])
        for h,P in enumerate(fields(arr)):
            val=conf(y[g],P[ix[g]]>=.5)[0];same(val,probe['values'][h,i,j,4+j0]);n+=len(val)
        del arr,P
    return n

def all_pairs():
    rows=read('probe_all');wins=read('probe_winners');ct=ee=nwins=0;assert len(rows)==1695
    for tag in ['color','gray','disc','cup','ima']:
        V=np.load('results/scores/probe_'+tag+'.npz')['values'];A=dict(np.load('results/witnesses/probe_'+tag+'.npz'));n=V.shape[1]
        for r in rows:
            if r['panel']!=tag:continue
            rep=int(r['seed'])-(45001 if tag in ('disc','cup')else 20261212);h=CONDS.index(r['condition']);x=MODELS.index(r['a']);y=MODELS.index(r['b']);d=V[h,:,:,x]-V[h,:,:,y];q=A[f'q_{rep}'];o=A[f'o_{rep}'];same(r['nominal'],d[np.arange(n),o].mean());same(r['full'],np.nanmean(d,axis=1).mean());assert np.array_equal(q,np.bincount(o,minlength=len(q)))
            for side,p,k in [(-1,'lo','low'),(1,'hi','high')]:ee+=endpoint(d,A[f'{p}_{rep}_{h}_{x}_{y}'],q,side,r[k]);ct+=1
            for margin,k in [(1.e-10,'reverse'),(.001,'both_001'),(.005,'both_005'),(.01,'both_010')]:assert int(r[k])==int(float(r['low'])< -margin and float(r['high'])>margin)
        for r in wins:
            if r['panel']!=tag:continue
            m=MODELS.index(r['model']);key=f'winner_{m}'
            if key in A:verify_winner(V[0],A['q_0'],A[key],m,r['best_feasible']);nwins+=1
            else:assert not int(r['strict'])
    print('verified',ct,ee,nwins);assert ct==3390;return ct,ee,nwins
if __name__=='__main__':
    t=time.monotonic();a=raw_bsds();b=raw_pap();c=raw_ima();d,e,f=all_pairs();stats=dict(status='PASS',new_scores=dict(bsds=a,pap=b,ima=c),endpoints=d,edge_checks=e,winners=f,seconds=time.monotonic()-t);print(stats);dump('results/tables/probe_replay.json',stats)

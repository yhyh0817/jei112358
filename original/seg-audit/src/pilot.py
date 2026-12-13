from pathlib import Path
import numpy as np, itertools, json, csv, cv2, duckdb as db
cv2.setNumThreads(2)

def chase():
    def dec(x,c):return cv2.imdecode(np.frombuffer(x['bytes'],np.uint8),c)
    for img,r1,r2,im,sub,eye in db.sql("select * from 'data/chase_*.parquet' order by image_id").fetchall():
        yield im,sub,dec(img,1),np.array([dec(r1,0)>0,dec(r2,0)>0])

def measures(pred,y):
    a=pred.sum();b=y.sum((1,2));c=(pred&y).sum((1,2))
    return 2*c/(a+b),c/(a+b-c)

def classic(img):
    g=img[:,:,1];mask=cv2.erode((cv2.GaussianBlur(g,(31,31),0)>15).astype(np.uint8),np.ones((25,25),np.uint8)).astype(bool)
    for sig in (3,7):
        x=cv2.GaussianBlur(g.astype(np.float32),(0,0),1.0)
        z=cv2.GaussianBlur(x,(0,0),sig)-x
        for thr in (3,5,7): yield f'line_{sig}_{thr}',(z>thr)&mask

def main():
    images=[];ids=[];names=[]
    for im,sub,img,labels in chase():
        pred=list(classic(img)); names=[a for a,b in pred]; ids.append(sub)
        images.append(np.array([measures(b,labels)[0] for a,b in pred]))
    ids=np.array(ids); rows=np.array(images); s=np.array([rows[ids==i].mean(0) for i in np.unique(ids)])
    assert len(s)==14 and (np.unique(ids,return_counts=True)[1]==2).all()
    n=len(s);k=n//2;ass=np.array(list(itertools.combinations(range(n),k)))
    out=[]
    for a,b in itertools.combinations(range(len(names)),2):
        v=s[:,a]-s[:,b]; u=v.mean();h=(v[:,0]-v[:,1])/2
        bd=(np.sort(h)[k:].sum()-np.sort(h)[:k].sum())/n
        real=(v[:,1].sum()+(v[:,0]-v[:,1])[ass].sum(axis=1))/n
        assert np.allclose([u-bd,u+bd],[real.min(),real.max()],atol=1e-10,rtol=0)
        e=v.mean(axis=0); flip=int(u-bd<0<u+bd); unseen=int(flip and e[0]*e[1]>0)
        out.append(dict(a=names[a],b=names[b],reader1=e[0],reader2=e[1],panel=u,low=u-bd,high=u+bd,flip=flip,unanimous_flip=unseen,probability=float((real*u<0).mean())))
    with open('results/pilot.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,out[0]);w.writeheader();w.writerows(out)
    np.savez('results/pilot.npz',names=names,scores=s,subjects=np.unique(ids),images=rows)
    print('means',s.mean((0,2)));print(len(ass),'allocations;',len(out),'pairs;',sum(r['flip'] for r in out),'reversible;',sum(r['unanimous_flip'] for r in out),'missed by whole-reader check')
    print('gate',any(r['flip'] and r['high']-r['low']>=.002 for r in out))
    for r in out:
        if r['flip']: print(r)
if __name__=='__main__':main()

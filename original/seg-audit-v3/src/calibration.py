from core3 import *
import cv2,zipfile
cv2.setNumThreads(1)
def metrics(r,y):
 r=r.astype('uint8');y=y.astype('uint8');a=int(r.sum());h=int(y.sum());assert min(a,h)>0
 def edge(x):return x-cv2.erode(x,np.array([[0,1,0],[1,1,1],[0,1,0]],np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
 e,f=edge(r),edge(y)
 def dist(x,z):return float(np.quantile(cv2.distanceTransform(1-z,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[x>0],.95))
 d=max(dist(e,f),dist(f,e));q=2*int((r&y).sum())/(a+h)
 def circ(x):return sum(cv2.arcLength(z,True) for z in cv2.findContours(x,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0])/float(np.sqrt(x.sum()))
 return [q,d/np.sqrt(a/np.pi),h/a,circ(y),circ(r)]
def eligible(m,t):return bool(m[0]>=t[0] and m[1]<=t[1] and t[2]<=m[2]<=t[3] and m[3]<=max(t[4],m[4]))
def topology(y):
 z=np.pad(y.astype('uint8'),1);return cv2.connectedComponents(z,connectivity=4)[0]==2 and cv2.connectedComponents(1-z,connectivity=8)[0]==2

def calibrate():
 ids=np.load(R/'results/scores/riga.npz')['ids'];assert len(ids)==745;res=[[],[]];summary=[]
 with zipfile.ZipFile(R/'data/riga_masks.zip') as z:
  for ix,key in enumerate(ids):
   a,b=[cv2.imdecode(np.frombuffer(z.read(f'RIGA_preprocessed/{key}-{v}.png'),np.uint8),0) for v in (5,6)];assert a.shape==b.shape
   x,y,w,h=cv2.boundingRect(a|b)
   for t,thr in enumerate([64,190]):
    A,B=[np.pad(u[y:y+h,x:x+w]>=thr,2) for u in (a,b)]
    if not A.any() or not B.any():continue
    m=metrics(A,B);res[t].extend([m,[m[0],m[1]/np.sqrt(m[2]),1/m[2],m[4],m[3]]])
   if ix%150==0:print('calibration',ix,now())
 for t,arr in enumerate(res):
  a=np.array(arr);q=lambda j,x:float(np.quantile(a[:,j],x));p=lambda x:[q(0,x),q(1,1-x),q(2,x/2),q(2,1-x/2),q(3,1-x)]
  summary.append(dict(target=['disc','cup'][t],pairs=len(arr)//2,skipped=len(ids)-len(arr)//2,main=p(.05),strict=p(.10)))
  np.save(O/f'calibration{t}.npy',a)
 save(O/'geometry_limits.json',summary);print(summary)

def export():
 z=np.load(R/'cache/pap/all.npz');ids=z['ids'];fold=z['fold'];q=z['y'];Y=q[np.arange(len(ids)),np.repeat(nom(244),2)].transpose(0,3,1,2).copy();del q
 assert Y.shape==(488,2,320,320);assert np.all(Y.sum((-1,-2))>0);np.save(D/'pap_R.npy',np.packbits(Y,axis=-1))
 for label in ['unet','resunet','fpn','atrous','rn18','swin']:
  pref='probe_' if label in ['rn18','swin'] else '';X=np.zeros_like(Y,dtype=bool)
  for f in range(4):
   ix=np.flatnonzero(fold==f);a=np.zeros((len(ix),2,320,320),np.float32)
   for seed in [17,43,89]:
    with np.load(R/f'results/predictions/{pref}pap_{label}_{seed}_{f}.npz') as p:assert np.array_equal(p['ids'],ids[ix]);a+=p['probs']
   X[ix]=a/3>=.5
  np.save(D/('pap_'+label+'.npy'),np.packbits(X,axis=-1));print('export',label,now())
 save(O/'public_spatial.json',dict(at=now(),files={f.name:sha(f) for f in D.glob('pap_*.npy')}))
if __name__=='__main__':
 keepawake();freeze('calibration_start',[Path(__file__),V/'src/core3.py',R/'data/riga_masks.zip',R/'cache/pap/all.npz']);calibrate();export()

from ingest import *
from PIL import Image
import io
x=np.load(D/'confirm_x.npy');y=np.unpackbits(np.load(D/'confirm_y.npy'),axis=-1).astype(bool);info=readcsv(O/'confirm_inventory.csv')
f=np.load(D/'forus_x.npy');p=np.load(R/'cache/pap/all.npz')['x'];z=zipfile.ZipFile(D/'KTest.zip')
def hp(img):
 u=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY).astype('float32');u=(u-cv2.GaussianBlur(u,(0,0),4.))[35:-35,35:-35];return u/np.linalg.norm(u)
h=np.stack([hp(i)for i in np.concatenate([x,f,p])]);n=len(h);u=h.reshape(n,-1);c=np.maximum(u[:336]@u.T,u[:336]@h[:,:,::-1].reshape(n,-1).T);c=np.triu(c,1);top=[(int(i),int(j),float(c[i,j])) for i,j in np.argwhere(c>=.98)];print('all',top);print('next',np.max(c[c<.98]));xx=[]
for i in (237,238):
 path=next(a for a in z.namelist()if '/1.0_Original_'in a and a.endswith('/'+info[i]['filename']));img=decode(z.read(path),1);xx.append(img);print(i,img.shape)
print('different native shapes', [q.shape for q in xx]);assert xx[0].shape!=xx[1].shape
fr=(y[:,:,0]&y[:,:,1]).sum((2,3))/y[:,:,1].sum((2,3));areas=y.sum((3,4));rel=areas/np.median(areas,axis=1)[:,None,:];print('unusual <.25 or >4',np.argwhere((rel<.25)|(rel>4)).tolist());assert np.argwhere(fr<.95).tolist()==[[35,2]]
files=[k for k in z.namelist() if '/3.0_Doctors_' in k and '/Expert 3/Bosch/' in k and Path(k).stem=='P28_Image1'];stats=[];ms={}
for name in files:
 blob=z.read(name);a=decode(blob,0);b=np.asarray(Image.open(io.BytesIO(blob)).convert('L'));assert np.array_equal(a,b);mat=(a>=128).astype('uint8');ms[name.split('/')[-2]]=mat;closed=cv2.findContours(mat,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)[0];stats.append(dict(name=name,sha=digest(blob),native_pixels=int(mat.sum()),components=cv2.connectedComponents(mat)[0]-1,contours=len(closed),contour_areas=[cv2.contourArea(q) for q in closed][:10],levels=np.unique(a).tolist()));print(stats[-1]);
print('native_overlap',int((ms['Disc']&ms['Cup']).sum()))
assert len(ms)==2;save(O/'confirm_quality.json',dict(at=now(),pairs=top,order=['confirm','forus','papila'],next_score=float(c[c<.98].max()),native_dims=[q.shape for q in xx],cut_diff=float(cv2.absdiff(x[237],x[238]).mean()),entries=[info[i] for i in [237,238,35]],mask_stats=stats,native_overlap=int((ms['Disc']&ms['Cup']).sum()),coverage_below_95=np.argwhere(fr<.95),extreme_area=np.argwhere((rel<.25)|(rel>4)),coverage_quantiles=np.percentile(fr,[0,.1,1,50])))

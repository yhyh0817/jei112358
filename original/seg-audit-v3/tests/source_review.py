"""Re-decode each source mask with Pillow. No dependency on ingest or on the research code."""
from pathlib import Path
import sys,zipfile,io,csv,hashlib,time,json,collections,datetime,os
from PIL import Image
import numpy as np,cv2
cv2.setNumThreads(1)
V=Path(__file__).resolve().parents[1];D=V/'data';O=V/'results'
def load(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(f):
 with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def review(group):
 assert group in ('forus','confirm');maskfile=D/f'{group}_y.npy';y=np.load(maskfile,mmap_mode='r');n=len(y);assert y.shape==(n,5,2,320,40)
 assert sha(maskfile)==load(O/f'{group}_audit.json')['hashes']['y']
 with (O/f'{group}_inventory.csv').open(encoding='utf-8-sig') as h:info=list(csv.DictReader(h))
 assert len(info)==n;cnt=0;enc=collections.Counter();start=time.perf_counter();per=[]
 with zipfile.ZipFile(D/'KTest.zip') as z:
  files=[x for x in z.namelist() if x.startswith('Test/3.0_Doctors_Annotations_Binary_OD_OC/')];assert len(files)==3360;lookup={p.rsplit('.',1)[0]:p for p in files};assert len(lookup)==3360
  for i,r in enumerate(info):
   assert i==int(r['row']);digest=hashlib.sha256()
   for e in range(5):
    for t,target in enumerate(('Disc','Cup')):
     base=f"Test/3.0_Doctors_Annotations_Binary_OD_OC/Expert {e+1}/{r['camera']}/{target}/{Path(r['filename']).stem}";blob=z.read(lookup[base]);digest.update(hashlib.sha256(blob).digest())
     with Image.open(io.BytesIO(blob)) as im:
      enc[im.mode]+=1;w,h=im.size;l=min(w,h);u=(w-l)//2;v=(h-l)//2;x=np.asarray(im.convert('L').crop((u,v,u+l,v+l)))
     if int(x.max())==1:x=x*255
     out=cv2.resize(x,(320,320),interpolation=cv2.INTER_AREA)>127
     assert np.array_equal(out,np.unpackbits(y[i,e,t],axis=-1)),(base,x.max(),np.sum(out));cnt+=1
   per.append(digest.hexdigest())
   if i%30==0:print(group,i,cnt,round(time.perf_counter()-start,2),flush=True)
 assert cnt==10*n;report=dict(group=group,count=cnt,modes=dict(enc),identical=True,source_digest_by_row=per,output=sha(maskfile),reader='Pillow, common OpenCV INTER_AREA',seconds=time.perf_counter()-start)
 with (O/f'{group}_source_review.json').open('x',encoding='utf8') as h:json.dump(report,h,indent=2)
 print(group,cnt,dict(enc),report['seconds'])
if __name__=='__main__':review(sys.argv[1])

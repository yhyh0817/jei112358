from core3 import *
from ingest import decode,crop
import duckdb,zipfile,io
from PIL import Image
import cv2

def verify_fusions(group):
 rows=readcsv(O/f'{group}_inventory.csv');z=zipfile.ZipFile(D/'KTest.zip');files={str(Path(n).with_suffix('').as_posix()):n for n in z.namelist() if n.startswith('Test/3.0') or n.startswith('Test/5.0')};conn=duckdb.connect(config={'threads':1});summary=[]
 for r in rows:
  c=r['camera'];x=Path(r['filename']).stem
  for tag,col in [('Disc','disc'),('Cup','cup')]:
   diff=int(r[col+'_majority_diff'])
   if not diff:continue
   path=f'Test/5.0_OD_OC_Mean_Median_Majority_STAPLE/{c}/{tag}/Majority/{x}';published=decode(z.read(files[path]),0)>0
   ref=conn.execute(f"select {col}_mask_majority.bytes from 'data/test-*.parquet' where camera=? and image_id=?",[c,x]).fetchone();mirror=decode(ref[0],0)>0
   ann=[];levels=[];pilcv=[]
   for i in range(1,6):
    key=files[f'Test/3.0_Doctors_Annotations_Binary_OD_OC/Expert {i}/{c}/{tag}/{x}'];blob=z.read(key);native=decode(blob,0);p=np.asarray(Image.open(io.BytesIO(blob)).convert('L'));levels.append(np.unique(native).tolist()[:12]);pilcv.append(int(np.count_nonzero((p>=128)!=(native>=128))));ann.append(native>=128)
   m=np.stack(ann);majority=m.sum(0)>=3;visible=np.where(mirror!=majority);a=crop(majority.astype(np.uint8)*255)>=128;b=crop(mirror.astype(np.uint8)*255)>=128
   report=dict(row=r['row'],file=r['filename'],target=col,diff=diff,decoder_diff=pilcv,published_mirror=int(np.count_nonzero(published!=mirror)),majority_mismatch=int(np.count_nonzero(majority!=published)),votes=m[:,visible[0],visible[1]].sum(0)[:10],changed_after_resize=int(np.count_nonzero(a!=b)),levels=levels);summary.append(report);print(report)
 return summary
if __name__=='__main__':save(O/f'{sys.argv[1]}_fusion_check.json',verify_fusions(sys.argv[1]))

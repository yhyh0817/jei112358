from core3 import *
import zipfile,duckdb,cv2,collections
from duplicates import group_pairs
cv2.setNumThreads(1)
def digest(b):return hashlib.sha256(b).hexdigest()
def crop(x):
 h,w=x.shape[:2];n=min(h,w);a,b=(h-n)//2,(w-n)//2
 return cv2.resize(x[a:a+n,b:b+n],(320,320),interpolation=cv2.INTER_AREA)
def phash(x):
 y=cv2.resize(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),(32,32),interpolation=cv2.INTER_AREA);v=cv2.dct(y.astype('float32'))[:8,:8].ravel()[1:];return int.from_bytes(np.packbits(v>np.median(v)).tobytes(),'little')
def decode(b,flag):
 x=cv2.imdecode(np.frombuffer(b,np.uint8),flag|cv2.IMREAD_IGNORE_ORIENTATION);assert x is not None;return x

def run(group):
 keepawake();pilot=group=='forus';assert pilot or load(O/'forus_pass.json')['passed'];p=D/'KTest.zip';assert p.stat().st_size==2694159596;assert group=='confirm';freeze('preprocess_confirm',[Path(__file__),O/'confirm_duplicates.json',V/'src/duplicates.py',V/'src/audit_confirm.py',V/'protocol/duplicate_revision.md',V/'protocol/external_input.md',V/'src/core3.py',D/'inventory.txt',V/'refs/otter.txt']);z=zipfile.ZipFile(p);names=z.namelist();images=sorted([x for x in names if '/1.0_Original_' in x]);active=[x for x in images if ('/Forus/' in x)==pilot];N=len(active);assert N==(31 if pilot else 305)
 masks={}
 for name in names:
  if '/3.0_Doctors_' in name:
   _,_,who,c,t,x=name.split('/');key=(c,Path(x).stem,int(who[-1]),t);assert key not in masks;masks[key]=name
 required={(v.split('/')[2],Path(v).stem,g,t)for v in images for g in range(1,6) for t in ('Disc','Cup')}
 assert len(masks)==3360 and set(masks)==required,(len(masks),list(set(masks)-required)[:3],list(required-set(masks))[:3]);assert len(images)==336
 q=duckdb.connect(config={'threads':1,'memory_limit':'1GB','temp_directory':str(V/'cache/duck')});q.execute("select camera,image_id,image.bytes,disc_mask_majority.bytes,cup_mask_majority.bytes from 'data/test-*.parquet' where (camera='Forus')=? order by 1,2",[pilot]);ref={}
 while True:
  v=q.fetchone()
  if v is None:break
  c,x,b,ds,cs=v;ref[c,x]=(digest(b),ds,cs)
 assert len(ref)==N
 orig=[];a0=[];y0=[];sigs=[];raw=[];rt=[];fgs=collections.Counter();start=time.perf_counter()
 for i,path in enumerate(active):
  c=path.split('/')[2];key=Path(path).stem;data=z.read(path);d=digest(data);assert d==ref[c,key][0],(c,key,'image mismatch');im=decode(data,1);X=crop(im)[:,:,::-1].copy();a0.append(X);Y=np.zeros((5,2,320,320),np.uint8);match=[];sizes=[]
  for j,t in enumerate(('Disc','Cup')):
   majority=np.zeros(im.shape[:2],np.uint8)
   for g in range(1,6):
    name=masks[c,key,g,t];m=decode(z.read(name),0);assert m.shape==im.shape[:2] and m.dtype==np.uint8,(path,name,m.shape,im.shape);vmax=int(m.max());fgs[vmax]+=1;assert vmax in (1,255),(c,key,g,t,vmax)
    if vmax==1:m*=255
    majority+=m>=128;Y[g-1,j]=crop(m)>=128;sizes.append(int(Y[g-1,j].sum()))
   expected=decode(ref[c,key][j+1],0);assert expected.shape==majority.shape
   match.append(int(np.count_nonzero((majority>=3)!=(expected>0))))
  y0.append(Y);sigs.append(phash(X));raw.append(d);rt.append(digest(X.tobytes()));orig.append(dict(row=i,camera=c,filename=Path(path).name,sha256=d,crop_sha256=rt[-1],phash=str(sigs[-1]),disc_majority_diff=match[0],cup_majority_diff=match[1],empty=sum(n==0 for n in sizes)))
  if i%30==0:print(group,i,c,match,round(time.perf_counter()-start,2),flush=True)
 dup=load(O/'confirm_duplicates.json');assert group_pairs(raw)==group_pairs(rt)==dup['repeated']['pixels']==dup['repeated']['crop']==dup['repeated']['bytes']==[[11,38]]
 assert [active[i]for i in (11,38)]==dup['details'][0]['paths'];assert [(a!=b).sum()for a,b in zip(y0[11].reshape(10,320,320),y0[38].reshape(10,320,320))]==[z['crop_diff']for z in dup['details'][0]['comparison']]
 old=[(f'PAPILA.{i}',phash(x),digest(x.tobytes())) for i,x in enumerate(np.load(R/'cache/pap/all.npz')['x'])];near=[]
 if not pilot:
  for d in readcsv(O/'forus_inventory.csv'):old.append(('Forus.'+d['row'],int(d['phash']),d['crop_sha256']));assert d['sha256'] not in raw
 for j,(ph,h) in enumerate(zip(sigs,rt)):
  for k,x,u in old:
   assert (h==u)==((j,k)==(38,'confirm.11')),(j,k);distance=(ph^x).bit_count()
   if distance<=4:near.append([j,k,distance])
  old.append((group+'.'+str(j),ph,h))
 y=np.array(y0);x=np.array(a0);summary=dict(group=group,n=N,cameras=dict(collections.Counter(z['camera'] for z in orig)),matched_images=N,unique=len(set(rt)),duplicates=dup['repeated'],phash_pairs=near,empty=int((y.sum((3,4))==0).sum()),native_max=dict(fgs),majority_nonidentical=[sum(bool(z[k+'_majority_diff']) for z in orig) for k in ('disc','cup')],majority_pixel_difference=[sum(z[k+'_majority_diff'] for z in orig) for k in ('disc','cup')],bos_candidate_prefixes=len(set(z['filename'].split('_')[0] for z in orig if z['camera']=='Bosch')),time_s=time.perf_counter()-start)
 np.save(D/f'{group}_x.npy',x);np.save(D/f'{group}_y.npy',np.packbits(y,axis=-1));writecsv(O/f'{group}_inventory.csv',orig);save(O/f'{group}_inventory.json',summary);print(summary)
if __name__=='__main__':run(sys.argv[1])

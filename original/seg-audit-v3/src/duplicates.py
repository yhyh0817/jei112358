from ingest import *
def group_pairs(v):
 o=collections.defaultdict(list)
 for i,x in enumerate(v):o[x].append(i)
 return [y for y in o.values() if len(y)>1]
if __name__=='__main__':
 keepawake();z=zipfile.ZipFile(D/'KTest.zip');imgs=sorted([x for x in z.namelist() if '/1.0_Original_' in x and '/Forus/' not in x]);keys=[(i.split('/')[2],Path(i).stem) for i in imgs];assert len(set(keys))==305
 q=duckdb.connect(config={'threads':1,'memory_limit':'1GB','temp_directory':str(V/'cache/duck')});q.execute("select camera,image_id,image.bytes from 'data/test-*.parquet' where camera!='Forus'");h={}
 while (row:=q.fetchone()) is not None:
  c,k,b=row;im=decode(b,1);cut=crop(im)[:,:,::-1].copy();h[c,k]=(digest(b),digest(im.tobytes()),digest(cut.tobytes()),phash(cut))
 assert set(h)==set(keys);rep={t:group_pairs([h[k][i] for k in keys]) for i,t in enumerate(('bytes','pixels','crop'))};print(rep,flush=True)
 masks={}
 for f in z.namelist():
  if '/3.0_Doctors_' in f:
   _,_,who,c,t,x=f.split('/');masks[c,Path(x).stem,int(who[-1]),t]=f
 details=[]
 for gr in sorted({tuple(g)for g0 in rep.values()for g in g0}):
  for a,b in itertools.combinations(gr,2):
   assert all(digest(z.read(imgs[j]))==h[keys[j]][0]for j in (a,b));res=[]
   for e,t in itertools.product(range(1,6),['Disc','Cup']):
    m,n=[decode(z.read(masks[*keys[j],e,t]),0)>0 for j in (a,b)];r,s=[crop(x.astype('uint8')*255)>=128 for x in (m,n)];res.append(dict(expert=e,structure=t,native_diff=int((m!=n).sum()) if m.shape==n.shape else None,crop_diff=int((r!=s).sum()),native_areas=[int(m.sum()),int(n.sum())]))
   info=dict(a=a,b=b,paths=[imgs[a],imgs[b]],hashes=[h[keys[a]],h[keys[b]]],comparison=res);print(info,flush=True);details.append(info)
 save(O/'confirm_duplicates.json',dict(at=now(),count=len(keys),repeated=rep,details=details))

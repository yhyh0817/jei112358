from fetch import *
import re

def ranged(url,name,size,hashval=None,ch=524288,workers=5):
    dst=ROOT/name
    def hsh(p):
        with open(p,'rb') as f: return hashlib.file_digest(f,'md5' if hashval and len(hashval)==32 else 'sha256').hexdigest()
    if dst.exists() and dst.stat().st_size==size and (not hashval or hsh(dst)==hashval):return dst
    if read_bytes()+size>35_000_000_000: raise ValueError('budget')
    folder=ROOT/'cache'/'parts'/dst.name; folder.mkdir(parents=True,exist_ok=True)
    def one(i):
        a=i*ch;b=min(size,a+ch)-1;p=folder/str(i)
        if p.exists() and p.stat().st_size==b-a+1:return p
        for k in range(4):
            n=0;status='error';err='';t=time.time()
            try:
                with requests.get(url,headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'},stream=True,timeout=(10,45)) as r:
                    if r.status_code!=206 or r.headers.get('Content-Range','').lower()!=f'bytes {a}-{b}/{size}':raise ValueError((r.status_code,r.headers.get('Content-Range')))
                    raw=r.raw.read(b-a+2);n=len(raw)
                    if n!=b-a+1:raise ValueError('length')
                    p.write_bytes(raw);status='ok'
            except Exception as e:err=str(e).split('?')[0][:180]
            with lock, LOG.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(file=name,url=url.split('?')[0],idx=i,start=a,bytes=n,result=status,error=err,seconds=round(time.time()-t,3),date=datetime.datetime.now().astimezone().isoformat()))+'\n')
            if status=='ok':
                if i%20==0:print(name,'block',i,'/',(size+ch-1)//ch)
                return p
            print(name,i,err); time.sleep(1+2*k)
        raise RuntimeError('failed block '+str(i))
    with ThreadPoolExecutor(workers) as pool: ps=list(pool.map(one,range((size+ch-1)//ch)))
    out=folder/'assembled'
    with open(out,'wb') as fo:
        for p in ps:fo.write(p.read_bytes())
    assert out.stat().st_size==size
    if hashval:assert hsh(out)==hashval,(hsh(out),hashval)
    out.replace(dst);print('assembled',name,hsh(dst));return dst
if __name__=='__main__':
    base='https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/BSDS300-'
    for args in [(base+'images.tgz','data/natural_images.tgz',22211847),(base+'human.tgz','data/natural_human.tgz',26709928),('https://zenodo.org/records/23158636/files/RIGA_preprocessed.zip?download=1','data/riga.zip',13583475,'34799d72c25a42c32d4cd70b3b775919')]:
        try:ranged(*args)
        except Exception as e:print('failed download',e)

"""Repeat dataset preparation in an isolated, automatically cleaned scratch directory under this project.
Compares uncompressed arrays, their dtype, shape and contents, and the split files. No training.
"""
from pathlib import Path
import sys,time,hashlib,csv,os,subprocess,tempfile,shutil
import numpy as np
from common import save,dump
R=Path.cwd().resolve();assert R.drive!='C:' and (R/'setup.ps1').is_file();TMP=(R/'cache/tmp').resolve();assert TMP.is_relative_to(R);TMP.mkdir(parents=True,exist_ok=True)
commands={'pilot':['pilot.py'],'pap':['prepare.py pap'],'bsds':['prepare.py bsds'],'ima':['ima_prepare.py split masks','ima_shift.py qc'],'riga':['riga.py','count_masks.py riga']}

def sha_array(x):
    x=np.ascontiguousarray(x);assert x.dtype.kind!='O';return hashlib.sha256(x.view('uint8')).hexdigest()
def sha_file(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compare(a,b):
    if a.suffix=='.npz':
        with np.load(a)as A,np.load(b)as B:
            assert set(A.files)==set(B.files),a;d=hashlib.sha256();sizes=0
            for key in sorted(A.files):
                x=A[key];sh=sha_array(x);shape=x.shape;dtype=x.dtype;sizes+=x.size;del x
                y=B[key];assert y.dtype==dtype and y.shape==shape and sh==sha_array(y),(a,key);del y
                d.update((key+repr(shape)+str(dtype)+sh).encode('utf8'))
            return len(A.files),sizes,d.hexdigest()
    assert a.suffix in ('.txt','.csv') and sha_file(a)==sha_file(b),a;return 0,0,sha_file(a)

def one(family):
    results=[];t=time.perf_counter();root=Path(tempfile.mkdtemp(prefix='prepare_retest_',dir=TMP)).resolve()
    try:
        for folder in ('cache','logs','results/tables','results/scores','results/witnesses','protocol','data'):(root/folder).mkdir(parents=True,exist_ok=True)
        with (R/'protocol/sources.lock.csv').open(encoding='utf8')as f:
            for rec in csv.DictReader(f):
                if rec['group']!=family:continue
                p=Path(rec['path']);new=(root/p).resolve();assert new.is_relative_to(root)and sha_file(R/p)==rec['sha256'];new.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(R/p,new)
        if family=='ima':shutil.copyfile(R/'protocol/ima_pool.txt',root/'protocol/ima_pool.txt')
        for cmd in commands[family]:
            file,*args=cmd.split();subprocess.run([sys.executable,str(R/'src'/file),*args],check=True,cwd=root,stdout=subprocess.DEVNULL)
        for name in ('protocol','cache','results'):
            for path in (root/name).rglob('*'):
                if path.suffix not in ['.txt','.csv','.npz'] or path.name=='ima_pool.txt':continue
                f=path.relative_to(root);old=R/f
                if family=='riga'and path.suffix=='.csv'and path.name not in ['riga.csv','riga_quality.csv']:continue
                k,size,sha=compare(path,old);results.append(dict(dataset=family,path=f.as_posix(),arrays=k,elements=size,sha256=sha))
        assert results;print(family,len(results),'files',sum(x['arrays']for x in results),'arrays',round(time.perf_counter()-t,1),'s')
    finally:
        dest=root.resolve(strict=True)
        if dest.parent!=TMP or not dest.is_relative_to(R) or not dest.name.startswith('prepare_retest_'):raise RuntimeError('scratch path changed')
        shutil.rmtree(dest)
    return results
if __name__=='__main__':
    groups=sys.argv[1:]or list(commands);rows=[];start=time.perf_counter()
    for family in groups:
        rows+=one(family);save('preprocessing_'+('replay'if not sys.argv[1:]else 'subset'),rows)
    if not sys.argv[1:]:
        info=dict(status='PASS',datasets=len(groups),files=len(rows),arrays=sum(r['arrays']for r in rows),elements=sum(r['elements']for r in rows),seconds=time.perf_counter()-start);dump('results/tables/preprocessing.json',info);print(info)

"""Three predeclared removal checks. Only select rows of the already computed predictions."""
from core3 import *
from collections import Counter

def selection(group):
 assert group in ('dedup','matched','screened');drop=[35,38,238] if group=='screened' else [38];a=nom(305);b=nom(305-len(drop));assert a[11]==a[38]==1
 keep=np.delete(np.arange(305),drop);idx=keep.copy();target=a[keep].copy();first=np.flatnonzero(target==0)[0];target[first]=1
 if group!='dedup':
  for e in range(2):idx[b==e]=keep[target==e]
 assert sorted(idx)==list(keep);changed=sorted(idx[a[idx]!=b].tolist());assert len(changed)==(1 if group!='dedup' else 133)
 if group!='dedup':assert changed==[int(keep[first])]
 return idx,changed

def subset(group):
 idx,changed=selection(group);n=len(idx);pred=load(O/'confirm_predictions.json');inv=readcsv(O/'confirm_inventory.csv');audit=load(O/'confirm_audit.json');assert audit['passed'] and len(inv)==305
 assert sorted(x['row']for x in inv if x['sha256']==inv[11]['sha256'])==['11','38'];assert len({inv[i]['sha256'] for i in idx})==len({inv[i]['crop_sha256'] for i in idx})==n
 freeze('selection_'+group,[Path(__file__),V/'protocol/duplicate_revision.md',V/'protocol/quality_revision.md',V/'src/core3.py',V/'tests/dedup_review.py',O/'confirm_audit.json',O/'confirm_inventory.csv',O/'confirm_predictions.json',V/'sensitivity.ps1'])
 rows=[]
 for j,i in enumerate(idx):
  v=inv[i].copy();v.update(row=j,original_row=int(i),original_expert=1+int(nom(305)[i]),current_expert=1+int(nom(n)[j]));rows.append(v)
 hashes={}
 for kind,ref in [('pred',pred['sha256']),('y',audit['hashes']['y'])]:
  src=D/f'confirm_{kind}.npy';assert sha(src)==ref;out=D/f'{group}_{kind}.npy';x=np.load(src,mmap_mode='r');assert np.array_equal(x[11],x[38])==(kind=='pred')
  with out.open('xb') as f:np.save(f,x[idx])
  hashes[kind]=sha(out)
 writecsv(O/f'{group}_inventory.csv',rows);save(O/f'{group}_inventory.json',dict(group=group,n=n,unique=n,cameras=dict(Counter(z['camera'] for z in rows)),removed=sorted(set(range(305))-set(idx.tolist())),preserved=n-len(changed),changed=changed,sha256=hashes,at=now()))
 save(O/f'{group}_predictions.json',dict(sha256=hashes['pred'],source='confirm',parent=pred['sha256'],checkpoints=pred['checkpoints'],at=now()));print(group,len(rows),len(changed))
if __name__=='__main__':subset(sys.argv[1])

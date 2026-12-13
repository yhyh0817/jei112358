from core3 import *
import cv2
cv2.setNumThreads(1)
def review(group):
 assert group=='confirm';freeze('input_review_confirm',[Path(__file__),V/'protocol/quality_revision.md',V/'src/quality.py',O/'confirm_quality.json',O/'confirm_inventory.csv',O/'confirm_inventory.json',V/'tests/source_review.py',V/'tests/direct_review.py']);quality=load(O/'confirm_quality.json');assert [z[:2]for z in quality['pairs']]==[[11,38],[237,238]]
 r=load(O/f'{group}_inventory.json');inventory=readcsv(O/f'{group}_inventory.csv');N=r['n'];assert len(inventory)==N and r['unique']==N-1 and group=='confirm' and r['duplicates']['crop']==[[11,38]] and r['matched_images']==N
 expected={'Forus':31} if group=='forus' else {'Bosch':41,'Remidio':264};assert r['cameras']==expected
 Y=np.unpackbits(np.load(D/f'{group}_y.npy'),axis=-1).astype(bool);assert Y.shape==(N,5,2,320,320);sizes=Y.sum((3,4));assert r['empty']==0;over=(Y[:,:,0]&Y[:,:,1]).sum((2,3));fra=over/sizes[:,:,1];print('cup covered by disc',np.min(fra),np.median(fra));assert np.median(fra)>.95 and np.argwhere(fra<.95).tolist()==quality['coverage_below_95']==[[35,2]] and sizes[35,2].tolist()==[80,489]
 X=np.load(D/f'{group}_x.npy');checklist={group:X,'PAPILA':np.load(R/'cache/pap/all.npz')['x']}
 if group!='forus':checklist['Forus']=np.load(D/'forus_x.npy')
 rec=[]
 def g(x):
  y=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype(np.float32);v=y-cv2.GaussianBlur(y,(0,0),4.0);v=v[35:-35,35:-35].ravel();return v/np.linalg.norm(v)
 for a,ix,d in r['phash_pairs']:
  key,j=ix.split('.');y=checklist[key][int(j)];sim=max(float(g(X[a])@g(x)) for x in [y,np.fliplr(y)]);rec.append([a,ix,d,sim]);print('near candidate',a,ix,d,sim)
 assert [(a,j,d)for a,j,d,sim in rec if sim>=.98]==[(38,'confirm.11',0),(238,'confirm.237',2)]
 assert np.array_equal(X[38],X[11]) and len({z['crop_sha256']for z in inventory})==len({z['sha256']for z in inventory})==304
 assert all(hashlib.sha256(x.tobytes()).hexdigest()==z['crop_sha256'] for z,x in zip(inventory,X))
 if max(r['majority_pixel_difference']):
  from fusion_check import verify_fusions
  note=O/f'{group}_fusion_check.json'
  if not note.exists():save(note,verify_fusions(group))
  details=load(note);assert len(details)==sum(r['majority_nonidentical'])
  assert all(not max(q['decoder_diff']) and not q['published_mirror'] and q['majority_mismatch']==q['diff'] and q['changed_after_resize']==0 for q in details)
 sigs={x:sha(D/f'{group}_{x}.npy') for x in ['x','y']};out=dict(passed=True,at=now(),group=group,n=N,source_matches=N,expert_masks=10*N,near=rec,min_containment=float(np.min(fra)),median_containment=float(np.median(fra)),median_area=np.median(sizes,axis=(0,1)),hashes=sigs);save(O/f'{group}_audit.json',out);print(out)
if __name__=='__main__':review(sys.argv[1])

from ima_eval import *

def chroma(x):
    hsv=cv2.cvtColor(x,cv2.COLOR_RGB2HSV);h,s,v=cv2.split(hsv);return np.mean((h>=75)&(h<=145)&(s>=120)&(v>=120))

def qc():
    agg=[];obs={}
    for split in ['train','test']:
        z=dict(np.load('cache/ima/'+split+'.npz'));n=len(z['x']);yy=z['y'];area=yy.sum((1,2))/P;ids=np.arange(n);score=np.array([chroma(x) for x in z['x']]);black=np.array([(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)<=12).mean() for x in z['x']]);obs[split+'_chroma']=score;obs[split+'_black']=black
        if split=='test':
            z.update(black=black,dup=np.load('cache/ima/ids.npz')['duplicate'],readers=np.array(READERS));splits=[(tag,*panel(z,tag))for tag in TAGS]
        else:splits=[('train',ids,ids[:,None])]
        for tag,rows,ix in splits:
            mask=ix>=0;pooled=area[ix[mask]];means=np.nanmean(np.where(mask,area[ix],np.nan),1);obs[tag+'_size']=means;flags=score[rows]>.01;obs[tag+'_marker_flag']=flags;obs[tag+'_rows']=rows
            agg.append(dict(panel=tag,n=len(rows),slots=len(pooled),empty=int((pooled==0).sum()),full=int((pooled==1).sum()),blue_proxy_n=flags.sum(),blue_proxy_rate=flags.mean(),black_rate=(black[rows]>.1).mean(),mean_area=pooled.mean(),median_area=np.median(pooled),case_median=np.median(means),small=(means<=.10).sum(),medium=((means>.10)&(means<=.50)).sum(),large=(means>.50).sum()))
    print(*agg,sep='\n');save('ima_shift_qc',agg);np.savez('cache/ima/shift.npz',**obs)

def audit():
    z=dict(np.load(SCORE));meta=dict(np.load('cache/ima/shift.npz'));out=[];wit={}
    for tag in ('primary','with_auto'):
        rows,ix=panel(z,tag);assert np.array_equal(rows,meta[tag+'_rows']);n=len(rows);V=z['values'][0,ix];V[ix<0]=np.nan;nom,q=sample_nom(ix>=0,20261212);area=meta[tag+'_size'];red=meta[tag+'_marker_flag'];size=np.searchsorted([.10,.50],area,side='left');assert n==len(area);stats=[]
        groups=[('small',size==0),('medium',size==1),('large',size==2),('chroma_low',~red),('chroma_high',red)] if tag=='primary' else [('no_full',~((z['ref'][ix]==P)&(ix>=0)).any(1))]
        for label,sel in groups:
            ii=np.flatnonzero(sel);k=len(ii);wit[tag+'_'+label+'_rows']=ii
            if k==0:continue
            v=V[ii];origs=nom[ii];loads=np.bincount(origs,minlength=len(q));wm=np.nanmean(v,axis=1).mean(0);wit[tag+'_'+label+'_nom']=origs
            for j,(a,b) in enumerate(PAIRS):
                obs,l,h=compare(v,origs,loads,a,b);wit[f'{tag}_{label}_{j}_lo']=l;wit[f'{tag}_{label}_{j}_hi']=h
                rec=dict(panel=tag,subset=label,n=k,a=KINDS[a],b=KINDS[b],mean_a=wm[a],mean_b=wm[b],**obs);out.append(rec)
                if label in ('small','medium','large'):stats.append(rec)
        if tag=='primary':
            for j,(a,b) in enumerate(PAIRS):
                rr=[x for x in stats if x['a']==KINDS[a] and x['b']==KINDS[b]];assert sum(x['n']for x in rr)==n
                record={k:sum(r[k]*r['n']for r in rr)/n for k in ('mean_a','mean_b','nominal','full','low','high','width','free_low','free_high','unpaired_low','unpaired_high')};s0,s1=record['low'],record['high'];out.append(dict(panel=tag,subset='size_stratified',n=n,a=KINDS[a],b=KINDS[b],**record,reverse=int(s0< -TOL and s1>TOL),both_001=int(s0<-.001 and s1>.001)))
    save('ima_shift',out);np.savez_compressed('results/witnesses/ima_shift.npz',**wit)
    for key in sorted(set(r['subset'] for r in out)):
        items=[r for r in out if r['subset']==key];print(key,items[0]['n'],sum(r['reverse']for r in items),sum(r['both_001']for r in items))
if __name__=='__main__':
    for k in sys.argv[1:]:{'qc':qc,'audit':audit}[k]()

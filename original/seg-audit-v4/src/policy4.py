"""Match all tiers within each fixed panel and tolerance, including the reversible cases."""
from common4 import *
from public_geometry import verify,eye
NAMES=['unet','resunet','fpn','atrous'];PAIRS=list(itertools.combinations(NAMES,2));TRANS=[(0,1),(1,2),(0,2)]
def tie_rows(group):
    out=V/'results';data=V/'data'/f'{group}_raw.npy';basis=load(out/f'{group}_input.json');assert basis['passed'] and sha(data)==basis['raw'];raw=np.load(data,mmap_mode='r');n=raw.shape[1];assert raw.shape==(12,n,1,2,8)
    z=load(out/f'{group}_pass.json');assert z['passed'];s=1-2*np.random.default_rng(20261212).permutation(np.arange(n)%2)
    info={x['task']:x for x in lines(out/f'{group}_organizer.jsonl')};read={x['task']:x for x in lines(out/f'{group}_read.jsonl')};cases=readcsv(out/f'{group}_cases.csv');rechecked={x['task']:x for x in lines(out/f'{group}_review.jsonl')}
    assert len(cases)==len(info)==len(rechecked)==(18 if group=='forus' else 108);assert len(read)==z['primary']
    bags=defaultdict(dict);audited=0;packets=0;facts={}
    for c in cases:
        t=int(c['task']);p=t//9;lev=(t//3)%3;tol=[0,1,20][t%3];model=PAIRS[p%6];target=['disc','cup'][p//6];key=(target,model[0],model[1],tol);o=info[t]
        assert o['task']==t and o['group']==c['group']==group and o['tier']==lev==int(c['tier']) and int(c['n'])==o['n']==n
        assert (c['target'],c['model_a'],c['model_b'],int(c['margin']))==key==(o['target'],o['model_a'],o['model_b'],o['margin']);assert lev not in bags[key]
        a=raw[p];base=a.sum(2);back=a[:,:,1];status=c['status'];stable=status=='stable';assert status in ['stable','flip'] and status==o['status']==rechecked[t]['status']
        # Re-evaluate the same maximum reversal from the raw panel for all three tiers.
        if p not in facts:
            score=[eye(tuple(x[0].tolist()),tuple(y[0].tolist()),-1,-1) for x,y in zip(base,back)]
            nom=sum(x[0] for x in score);assert nom;sgn=1 if nom>0 else -1
            free=[sgn*(q[0] if d==1 else q[3]) for q,d in zip(score,s)];other=[sgn*(q[3] if d==1 else q[0]) for q,d in zip(score,s)]
            worst=sum(other)+sum(sorted(x-y for x,y in zip(free,other))[:int((s==1).sum())]);facts[p]=(nom/n,-worst/n)
        gap,rev=facts[p];assert abs(float(gap)-float(c['mean_gap']))<1e-13 and abs(float(rev)-float(c['max_reversal']))<1e-13
        assert stable==(rev<=F(tol,1000));audited+=1
        item=dict(task=t,level=lev,state=status,classification=c['classification'],n=n,gap=float(gap),max_reversal=float(rev),extra_summary=n*lev)
        if stable:
            h=o['joint'];f=o['fixed'];r=read[t];k=o['b'];j=h['ub'];packet=V/h['packet'];assert sha(packet)==h['sha256'];assert h['closed'] and j==h['lb']==int(c['joint_lb'])==int(c['joint_ub'])==r['m']
            assert o['b']==r['b']==int(c['b']) and f['lb']==f['ub']>=j>=k and c['classification']==r['classification']
            assert (r['classification']=='simple')==(k==j);assert r['source']==h['packet'] and c['packet']==h['packet']
            with np.load(packet,allow_pickle=False) as pub:
                assert np.array_equal(pub['s'],s) and np.array_equal(pub['base'],base) and int(pub['margin_milli'])==tol and int(pub['level'])==lev
                W=pub['backup'][:,0,0]>=0;assert W.sum()==j and np.array_equal(pub['backup'][W],back[W]) and (pub['backup'][~W]==-1).all()
                assert np.array_equal(pub['area'],back.sum(2)) if lev>0 else (pub['area']==-1).all()
                assert np.array_equal(pub['overlap'],back[:,:,4:].sum(2)) if lev==2 else (pub['overlap']==-1).all()
            v=verify(packet);assert v['primary']==k and v['extra']==j-k;packets+=1
            item.update(K=k,J=j,extra=j-k,needs=int(j>k),fixed=f['ub'],internal=int(r['classification']=='interior'),shorter=int(r['classification'] in ['endpoint','interior','other']),unresolved=int(r['classification']=='open'))
        else:assert t not in read and c['classification']=='flip'
        bags[key][lev]=item
    outrows=[]
    for key,bag in sorted(bags.items()):
        assert set(bag)=={0,1,2} and len({(x['state'],x['gap'],x['max_reversal']) for x in bag.values()})==1
        w=dict(group=group,target=key[0],model_a=key[1],model_b=key[2],margin_milli=key[3],n=n,status=bag[0]['state'],mean_gap=bag[0]['gap'],max_reversal=bag[0]['max_reversal'])
        for i in range(3):
            for k,v in bag[i].items():
                if k not in ['level','n','state','gap','max_reversal']:w[f'{k}{i}']=v
        if w['status']=='stable':assert w['K0']>=w['K1']>=w['K2'],w
        outrows.append(w)
    assert len(outrows)*3==audited
    return outrows,dict(group=group,raw=basis['raw'],n=n,quotas=[int((s==j).sum()) for j in [1,-1]],audited=audited,packets=packets,matched=len(outrows),stable=packets//3,flip=(audited-packets)//3)

def summarize(rows):
    agg=[];changes=[];levels=[];group=rows[0]['group'];stable=[r for r in rows if r['status']=='stable']
    for i in range(3):
        s=dict(group=group,tier=i,stable=len(stable),flip=len(rows)-len(stable))
        for k in ['K','J','extra','needs','fixed','internal','shorter','unresolved','extra_summary']:s[k]=sum(z[k+str(i)] for z in stable)
        levels.append(s)
    for x,y in TRANS:
        for metric in ['K','J','extra','needs','fixed','internal','shorter','unresolved']:
            a,b=[np.array([q[metric+str(k)] for q in stable]) for k in [x,y]];d=b-a
            agg.append(dict(group=group,levels=f'{x}-{y}',metric=metric,pairs=len(a),before=a.sum(),after=b.sum(),delta=d.sum(),relative=float(d.sum()/a.sum()) if a.sum() else '',decrease=(d<0).sum(),tie=(d==0).sum(),increase=(d>0).sum(),min_delta=d.min(),median=np.median(d),max_delta=d.max()))
        transitions=Counter((r[f'classification{x}'],r[f'classification{y}']) for r in rows)
        for (a,b),num in sorted(transitions.items()):changes.append(dict(group=group,levels=f'{x}-{y}',before=a,after=b,n=num))
    return agg,changes,levels

def run(stage):
    pilot=stage=='pilot';assert pilot or stage=='full'
    if not pilot:confirm()
    lock('policy_code',[Path(__file__).resolve(),T/'src/common4.py',R/'tests/public_geometry.py']);check(300);allrows=[];summary=[];trans=[];levels=[];reports=[]
    for group in (['forus'] if pilot else ['confirm','dedup','matched','screened']):
        rows,r=tie_rows(group);a,b,c=summarize(rows);allrows+=rows;summary+=a;trans+=b;levels+=c;reports.append(r);print(r,flush=True)
    for suffix,out in [('pairs',allrows),('effects',summary),('transitions',trans),('levels',levels)]:writecsv(O/f'{stage}_policy_{suffix}.csv',out)
    save(O/f'{stage}_policy.json',dict(at=now(),passed=True,reports=reports))
if __name__=='__main__':run(sys.argv[1])

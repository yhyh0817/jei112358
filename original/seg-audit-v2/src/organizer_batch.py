from organizer import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import traceback

def task(arg):
    j,mode,review,row=arg
    assert time.time()+122<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()
    with np.load(bank_path) as bank:
        if review:return recheck(j,bank,row)
        return solve(j,bank,mode,60.)

def batch(repeat):
    mode='organizer';tag=mode+('_review' if repeat else '');start=ts();cases=sorted(int(f.stem) for f in (root/'results/witnesses/public_two/transfer_counts').glob('*.npz'));assert len(cases)==138
    assert json.loads((OUT/'joint_public_pilot_done.json').read_text())['passed'];assert json.loads((OUT/'organizer_pilot_review_done.json').read_text())['closed']==4
    for f,h in json.loads((V/'protocol/organizer_start.json').read_text())['sha256'].items():assert sha(f)==h
    done={};out=OUT/(tag+'.jsonl');tmp=V/'archive'/tag;tmp.mkdir(parents=True,exist_ok=True);assert not out.exists();prev={}
    if repeat:
        assert sha(OUT/'organizer.jsonl')==json.loads((OUT/'organizer_done.json').read_text())['sha256'];prev={z['task']:z for z in [json.loads(x)for x in (OUT/'organizer.jsonl').read_text().splitlines()]}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures={}
        for j in cases:
            f=tmp/f'{j}.json'
            if f.exists():done[j]=json.loads(f.read_text());continue
            futures[pool.submit(task,(j,mode,repeat,prev.get(j)))]=j
        for future in as_completed(futures):
            j=futures[future];f=tmp/f'{j}.json'
            try:r=future.result()
            except Exception:
                (tmp/f'{j}_error.txt').write_text(traceback.format_exc());print('error',j);continue
            f.write_text(json.dumps(r,default=lambda x:x.item()));done[j]=r
            print(len(done),j,r.get('lb',r.get('checked')),r.get('ub',r.get('upper')),r.get('issue',r.get('rule')),round(r['seconds'],2),'elapsed',round(ts()-start,1))
    assert len(done)==len(cases);rows=[done[j] for j in cases];out.write_text(''.join(json.dumps(x,default=lambda y:y.item())+'\n' for x in rows),encoding='utf8')
    z=dict(n=len(rows),seconds=ts()-start,sha256=sha(out),closed=sum(x.get('closed',x.get('pass_lower'))for x in rows),at=datetime.datetime.now().astimezone().isoformat());(OUT/(tag+'_done.json')).write_text(json.dumps(z,indent=2));print(z)
if __name__=='__main__':
    f=ct.windll.kernel32.SetThreadExecutionState;f.argtypes=[ct.c_uint32];f.restype=ct.c_uint32;assert f(0x80000001)
    try:batch(sys.argv[1]=='review')
    finally:f(0x80000000)

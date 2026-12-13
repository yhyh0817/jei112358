"""A single research run can be continued from an existing completed block. Never submits work externally."""
import datetime,time,sys,subprocess,os,json,hashlib,itertools
from pathlib import Path
K=('unet','resunet','fpn','atrous');S=(17,43,89)

def stamp():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def ready(name,epochs):
    f=Path('logs')/(name+'.json');p=Path('results/predictions')/(name+'.npz');m=Path('results/models')/(name+'.pt')
    if not (f.exists() and p.exists() and m.exists()):return False
    try:h=json.loads(f.read_bytes())
    except ValueError:return False
    return len(h['training'])==epochs and h['checkpoint_sha256']==hashlib.sha256(m.read_bytes()).hexdigest()

def fit_ids(task):
    return [f'{task}_{m}_{s}'+('' if task=='ima' else f'_{f}')for s,m,f in itertools.product(S,K,range(4 if task=='pap' else 1))]

def wait_for(task,epochs):
    names=fit_ids(task);pending=set(names);last=0;timer=time.monotonic()
    while pending:
        assert time.time()<datetime.datetime.fromisoformat(os.environ['RESEARCH_DEADLINE']).timestamp()
        pending={name for name in pending if not ready(name,epochs)}
        if len(pending)!=last:
            print(stamp(),task,'remaining',len(pending),flush=True);last=len(pending);timer=time.monotonic()
        if time.monotonic()-timer>1800:raise RuntimeError('Training pipeline made no progress in 30 minutes. Inspect logs.')
        if pending:time.sleep(20)
    print(stamp(),task,'validated',len(names),'traces and checkpoints',flush=True)

def execute(tag,*args):
    print(stamp(),tag,'start',args,flush=True);folder=Path('logs');path=folder/(tag+'.log');k=0
    while path.exists():k+=1;path=folder/(tag+'_'+str(k)+'.log')
    with path.open('wb') as log:
        run=subprocess.run([sys.executable,*args],stdout=log,stderr=subprocess.STDOUT)
    print(stamp(),tag,'finished',run.returncode,str(path),flush=True);run.check_returncode()

def main(mode):
    if mode=='ima_train':
        wait_for('pap',36);assert Path('cache/ima/train.npz').is_file() and Path('cache/ima/test.npz').is_file()
        execute('train_ima','src/fit_ima.py');wait_for('ima',20);execute('ima_score','src/ima_eval.py','scores');execute('ima_first','src/ima_eval.py','test')
    elif mode=='pap_scores':
        wait_for('pap',36);execute('pap_score','src/score_pap.py');execute('pap_counts','src/count_masks.py','pap');execute('pap_audit','src/pap_audit.py');execute('pap_retention','src/retention.py','pair');execute('online_pap','src/online.py','pap');execute('pap_replay','tests/verify_replays.py','pap')
    else:raise ValueError(mode)
if __name__=='__main__':main(sys.argv[1])

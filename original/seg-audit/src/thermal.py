"""Throttle only this job. No machine-wide power or driver changes."""
from pathlib import Path
import time,subprocess,datetime,os
_last=0

def heat_guard(where):
    global _last
    interval,limit=(6,83) if where.startswith('ima_') else (10,84)
    if os.environ.get('AUDIT_COOL','0')!='1' or time.monotonic()-_last<interval:return
    while True:
        a=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used','--format=csv,noheader,nounits'],encoding='utf8',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=12).strip().splitlines()[0]
        temp=int(a.split(',')[0]); _last=time.monotonic()
        with open('logs/thermals.csv','a') as f:f.write(datetime.datetime.now().isoformat()+','+where+','+a+'\n')
        if temp<limit:return
        print('cooling',temp,'C',where);time.sleep(16)
        if time.time()>datetime.datetime.fromisoformat(os.environ.get('RESEARCH_DEADLINE','2099-12-31T00:00:00+08:00')).timestamp():raise TimeoutError('deadline')

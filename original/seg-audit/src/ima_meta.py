from concurrent.futures import ThreadPoolExecutor
from fetch import get
import re,json
from pathlib import Path
f=get('https://zenodo.org/api/records/14201692','references/ima_zenodo.json');z=json.load(open(f));print([(q['key'],q['size'],q['checksum']) for q in z['files']]);print(z['metadata'].get('license'));print(z['metadata']['title'],z['id']);print(z['links'].get('latest'))
def meta(q):
    if q['size']<30_000_000 and ('metadata' in q['key'] or q['key'].endswith('.txt')):get(q['links']['self'],'data/ima/'+q['key'],30_000_000,35,q['checksum'].split(':')[1])
with ThreadPoolExecutor(2) as pool:list(pool.map(meta,z['files']))

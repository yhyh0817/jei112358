from pathlib import Path
from ranges import ranged
from common import dump
import hashlib,json
weights={'rn18':('resnet18-f37072fd.pth',46830571),'swin':('swin_t-704ceda3.pth',113445839)}
manifest=Path('protocol/probe_weights.json')
if __name__=='__main__':
    records=json.loads(manifest.read_text()) if manifest.is_file() else {}
    for name,(file,size)in weights.items():
        url='https://download.pytorch.org/models/'+file;place='data/'+file;digest=records.get(name,{}).get('sha256');path=ranged(url,place,size,digest,ch=1048576,workers=4);h=hashlib.sha256(path.read_bytes()).hexdigest();assert h.startswith(file.split('-')[-1][:-4]);records[name]=dict(encoder=name,path=place,size=size,url=url,sha256=h);dump(manifest,records);print(name,h)

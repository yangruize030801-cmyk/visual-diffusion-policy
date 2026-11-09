import argparse,hashlib,json,time
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--path',required=True);p.add_argument('--output',required=True);a=p.parse_args()
path=Path(a.path);d=torch.load(path,map_location='cpu',weights_only=True)
if d['epoch']!=2000:raise RuntimeError('DP epoch not 2000')
for key in ['model','ema']:
    if not d[key] or not all(torch.isfinite(t).all() for t in d[key].values()):raise RuntimeError('invalid DP weights')
r={'state':'complete','epoch':2000,'checkpoint':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'finished_unix':time.time()}
Path(a.output).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))

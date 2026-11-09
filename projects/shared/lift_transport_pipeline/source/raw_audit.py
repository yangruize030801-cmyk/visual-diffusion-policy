import argparse, hashlib, json
from pathlib import Path
import h5py
p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--path',required=True);a=p.parse_args();path=Path(a.path)
h=hashlib.sha256()
with path.open('rb') as f:
    for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
with h5py.File(path,'r') as f:
    names=list(f['data'])
    if len(names)!=200:raise RuntimeError(f'expected 200, got {len(names)}')
    meta=json.loads(f['data'].attrs['env_args']);expected='Lift' if a.task=='lift' else 'TwoArmTransport'
    if meta['env_name']!=expected:raise RuntimeError(meta['env_name'])
    if meta['env_version']!='1.4.1':raise RuntimeError(meta['env_version'])
    count=0;adim=7 if a.task=='lift' else 14
    for n in names:
        g=f['data'][n];ac=g['actions'][()];st=g['states'][()]
        if ac.shape[1]!=adim or len(st)!=len(ac):raise RuntimeError(n)
        if not g.attrs.get('model_file'):raise RuntimeError('missing XML')
        count+=len(ac)
r={'state':'complete','task':a.task,'num_demos':len(names),'transitions':count,'action_dim':adim,'bytes':path.stat().st_size,'sha256':h.hexdigest(),'env_name':meta['env_name'],'env_version':meta['env_version']}
(path.parent/'RAW_AUDIT.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))

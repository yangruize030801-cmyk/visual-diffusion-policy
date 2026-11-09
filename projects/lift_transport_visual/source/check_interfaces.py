import os,sys,json,hashlib,subprocess
from pathlib import Path
from copy import deepcopy
ROOT=Path('/home/yrz/lift_transport_visual');sys.path.insert(0,str(ROOT/'source'))
from run_pipeline import ENV,PY
os.environ.update(ENV)
import torch,numpy as np,hydra
from omegaconf import OmegaConf
OmegaConf.register_new_resolver('eval',eval,replace=True)
for task in ['lift','transport']:
    root=ROOT/task
    folder=root/'preflight/interface_fixture';folder.mkdir(parents=True,exist_ok=True)
    pre=OmegaConf.load(root/'config/dp.yaml');OmegaConf.resolve(pre)
    torch.manual_seed(42)
    model=hydra.utils.instantiate(pre.model)
    path=folder/'untrained_fixture.pt'
    torch.save({'epoch':0,'model':model.state_dict(),'ema':model.state_dict()},path)
    del model;torch.cuda.empty_cache()
    c=OmegaConf.load(root/'config/dsrl.yaml')
    c.base_policy_path=str(path);c.base_policy_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    norm=folder/'normalization.npz';np.savez(norm,obs_min=-np.ones(int(c.obs_dim),np.float32),obs_max=np.ones(int(c.obs_dim),np.float32),action_min=-np.ones(int(c.action_dim),np.float32),action_max=np.ones(int(c.action_dim),np.float32))
    c.normalization_path=str(norm)
    meta=json.loads((ROOT/f'code/dppo/cfg/robomimic/env_meta/{task}-img.json').read_text())
    meta['env_kwargs']['camera_names']=[k[:-6] for k in c.env.image_keys]
    meta['env_kwargs']['camera_heights']=96;meta['env_kwargs']['camera_widths']=96
    mpath=folder/'env.json';mpath.write_text(json.dumps(meta,indent=2)+'\n')
    c.robomimic_env_cfg_path=str(mpath)
    cfg=folder/'config.yaml';OmegaConf.save(c,cfg)
    (folder/'FIXTURE.json').write_text(json.dumps({'kind':'interface_validation_only','trained_policy':False,'formal_evaluation':False,'normalization':'synthetic unit range; production uses training dataset only'},indent=2)+'\n')
    r=subprocess.run([PY,'-u',str(ROOT/'source/preflight_visual_dsrl_125k.py'),'--config',str(cfg),'--output-dir',str(folder/'checks')],env=ENV)
    print('INTERFACE_VALIDATION_EXIT',task,r.returncode,flush=True)
    if r.returncode:sys.exit(r.returncode)

import os,sys,json,subprocess
from pathlib import Path
ROOT=Path('/home/yrz/lift_transport_visual');sys.path.insert(0,str(ROOT/'source'))
from run_pipeline import ENV,PY
from omegaconf import OmegaConf
for task in ['lift','transport']:
    fixture=ROOT/task/'preflight/interface_fixture';folder=ROOT/task/'preflight/eval_route'
    folder.mkdir(parents=True,exist_ok=True)
    c=OmegaConf.load(fixture/'config.yaml');c.env.max_episode_steps=16
    cfg=folder/'config.yaml';OmegaConf.save(c,cfg)
    for mode in ['dp','dsrl']:
        out=folder/'results'
        if (out/('visual_'+mode+'_result.json')).exists():continue
        cmd=[PY,'-u',str(ROOT/'source/evaluate.py'),'--config',str(cfg),'--output-dir',str(out),'--mode',mode,'--n-envs','2','--episodes-per-worker','1']
        if mode=='dsrl':cmd+=['--model',str(fixture/'checks/save_restore_model.zip')]
        r=subprocess.run(cmd,env=ENV,cwd=ROOT/'source')
        if r.returncode:sys.exit(r.returncode)
    print('PAIRED_EVALUATOR_SMOKE_PASSED',task,flush=True)

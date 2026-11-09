import fcntl, hashlib, json, math, os, resource, subprocess, sys, time, traceback
resource.setrlimit(resource.RLIMIT_NOFILE,(65536,resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
from pathlib import Path
ROOT=Path('/home/yrz/lift_transport_visual')
SOURCE=ROOT/'source'
PY='/home/yrz/Transport/work/envs/dsrl39/bin/python'
ENV=dict(os.environ)
ENV.update({'MUJOCO_GL':'egl','PYOPENGL_PLATFORM':'egl','MPLBACKEND':'Agg','MUJOCO_PY_MUJOCO_PATH':'/home/yrz/.mujoco/mujoco210','LD_LIBRARY_PATH':'/home/yrz/.mujoco/mujoco210/bin:/usr/lib/wsl/lib:/usr/lib/nvidia:'+ENV.get('LD_LIBRARY_PATH',''),'PYTHONPATH':f'{SOURCE}:{ROOT}/code:{ROOT}/code/dppo:{ROOT}/code/stable-baselines3','D4RL_SUPPRESS_IMPORT_ERROR':'1','WANDB_MODE':'disabled','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
STATE={}
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,p)
def status(task,stage,state='running',**extra):
    STATE.update({'state':state,'task':task,'stage':stage,'updated_unix':time.time(),**extra});write(ROOT/'QUEUE_STATUS.json',STATE);print('QUEUE '+json.dumps(STATE),flush=True)
def run(task,stage,args):
    status(task,stage)
    logdir=ROOT/task/'logs';logdir.mkdir(parents=True,exist_ok=True)
    with open(logdir/(stage+'.log'),'ab',buffering=0) as f:
        proc=subprocess.Popen(args,env=ENV,cwd=SOURCE,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
        status(task,stage,child_pid=proc.pid,log=str(logdir/(stage+'.log')))
        code=proc.wait()
    if code:raise RuntimeError(f'{task} {stage} exited {code}; see {logdir/(stage+".log")}')
    write(logdir/(stage+'.done.json'),{'state':'complete','args':args,'finished_unix':time.time()})
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def download(task):
    dest=ROOT/task/'data/raw';p=dest/'demo_v141.hdf5'
    if p.exists():return p
    info=json.loads((dest/'DOWNLOAD.json').read_text())
    deadline=time.time()+4000
    status(task,'download')
    while time.time()<deadline:
        proc=Path('/proc')/str(info['pid'])/'stat'
        if not proc.exists() or proc.read_text().split()[2]=='Z':break
        status(task,'download',downloaded_bytes=(dest/'demo_v141.hdf5.part').stat().st_size)
        time.sleep(20)
    else:raise TimeoutError('dataset download did not finish')
    # Audit in the training environment; a partial HDF5 must never be accepted.
    run(task,'raw_audit',[PY,str(SOURCE/'raw_audit.py'),'--task',task,'--path',str(dest/'demo_v141.hdf5.part')])
    os.replace(dest/'demo_v141.hdf5.part',p)
    return p
def prepare(task):
    from omegaconf import OmegaConf
    root=ROOT/task;raw=download(task)
    cfg=OmegaConf.load(root/'config/dsrl.yaml')
    cameras=[k[:-6] for k in cfg.env.image_keys]
    image=root/'data/image/dual_rgb.hdf5';image.parent.mkdir(parents=True,exist_ok=True)
    if not (root/'logs/render_full.done.json').exists():
        # A single demonstration checks rendering before the 200-demo batch.
        smoke=image.parent/'smoke1.hdf5'
        if not (root/'logs/render_smoke.done.json').exists():
            run(task,'render_smoke',[PY,'-u',str(SOURCE/'dataset_states_to_obs.py'),'--dataset',str(raw),'--output_name',str(smoke),'--done_mode','2','--camera_names',*cameras,'--camera_height','96','--camera_width','96','--exclude-next-obs','--compress','--n','1'])
        if image.exists():raise RuntimeError(f'partial image dataset requires inspection: {image}')
        run(task,'render_full',[PY,'-u',str(SOURCE/'dataset_states_to_obs.py'),'--dataset',str(raw),'--output_name',str(image),'--done_mode','2','--camera_names',*cameras,'--camera_height','96','--camera_width','96','--exclude-next-obs','--compress'])
    run(task,'conversion',[PY,'-u',str(SOURCE/'prepare_data.py'),'--task',task,'--root',str(root)])
def train_dp(task):
    from omegaconf import OmegaConf
    root=ROOT/task;dp=root/'runs/dp'
    checkpoint=dp/'checkpoint/state_2000.pt'
    if not (root/'logs/dp_smoke.done.json').exists():
        run(task,'dp_smoke',[PY,str(ROOT/'code/dppo/script/run.py'),'--config-dir='+str(root/'config'),'--config-name=dp','train.n_epochs=1','train.save_model_freq=1','logdir='+str(root/'runs/dp_smoke')])
    if not (root/'logs/pipeline_preflight.done.json').exists():
        cfg=OmegaConf.load(root/'config/dsrl.yaml');cfg.base_policy_path=str(root/'runs/dp_smoke/checkpoint/state_1.pt');cfg.base_policy_sha256=digest(cfg.base_policy_path)
        path=root/'config/smoke_dsrl.yaml';OmegaConf.save(cfg,path)
        run(task,'pipeline_preflight',[PY,str(SOURCE/'preflight_visual_dsrl_125k.py'),'--config',str(path),'--output-dir',str(root/'preflight/smoke')])
    if not checkpoint.exists():
        run(task,'dp_train',[PY,str(ROOT/'code/dppo/script/run.py'),'--config-dir='+str(root/'config'),'--config-name=dp'])
    run(task,'dp_checkpoint_audit',[PY,str(SOURCE/'audit_dp.py'),'--path',str(checkpoint),'--output',str(root/'runs/DP_COMPLETE.json')])
    cfg=OmegaConf.load(root/'config/dsrl.yaml');cfg.base_policy_sha256=digest(checkpoint);OmegaConf.save(cfg,root/'config/dsrl.yaml')
    run(task,'formal_preflight',[PY,str(SOURCE/'preflight_visual_dsrl_125k.py'),'--config',str(root/'config/dsrl.yaml'),'--output-dir',str(root/'preflight/formal')])
def evaluate(task,mode):
    root=ROOT/task;out=root/'eval'
    if (out/('visual_'+mode+'_result.json')).exists():return
    args=[PY,'-u',str(SOURCE/'evaluate.py'),'--config',str(root/'config/dsrl.yaml'),'--mode',mode,'--output-dir',str(out)]
    if mode=='dsrl':args+=['--model',str(root/'runs/dsrl/final_model.zip')]
    run(task,'eval_'+mode,args)
def dsrl(task):
    root=ROOT/task
    if not (root/'runs/dsrl/COMPLETED.json').exists():
        run(task,'dsrl_train',[PY,'-u',str(SOURCE/'train_visual_dsrl_125k.py'),'--config',str(root/'config/dsrl.yaml'),'--run-dir',str(root/'runs/dsrl')])
    run(task,'dsrl_checkpoint_audit',[PY,str(SOURCE/'audit_dsrl.py'),'--run-dir',str(root/'runs/dsrl')])
def finish(task):
    root=ROOT/task
    dp=json.loads((root/'eval/visual_dp_result.json').read_text());ds=json.loads((root/'eval/visual_dsrl_result.json').read_text())
    for r in [dp,ds]:
        if r['state']!='complete' or r['num_episodes']!=200 or r['action_contract']['wrapper_dp_decode_calls']!=0:raise RuntimeError('evaluation audit failed')
    dpis={(e['env_index'],e['episode_index_within_worker']):e['initial_state_sha256'] for e in dp['episodes']}
    dsis={(e['env_index'],e['episode_index_within_worker']):e['initial_state_sha256'] for e in ds['episodes']}
    if dpis!=dsis:raise RuntimeError('paired evaluation initial states differ')
    report={'paired_initial_states_verified':True,'state':'complete','task':task,'dp_checkpoint_sha256':dp['base_policy_sha256'],'dsrl_model_sha256':ds['model_sha256'],'visual_dp':{k:dp[k] for k in ['num_episodes','successes','success_rate']},'visual_dsrl':{k:ds[k] for k in ['num_episodes','successes','success_rate']},'success_rate_delta':ds['success_rate']-dp['success_rate'],'finished_unix':time.time()}
    write(root/'COMPLETED.json',report)
def main():
    lock=open(ROOT/'queue.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Complete both visual DPs first, then each 125k DSRL extension.
    for task in ['lift','transport']:
        status(task,'preparing');prepare(task);train_dp(task);evaluate(task,'dp')
    for task in ['lift','transport']:
        dsrl(task);evaluate(task,'dsrl');finish(task)
    reports={t:json.loads((ROOT/t/'COMPLETED.json').read_text()) for t in ['lift','transport']}
    write(ROOT/'COMPLETED.json',{'state':'complete','tasks':reports,'finished_unix':time.time()})
    status('all','complete','complete')
if __name__=='__main__':
    try:main()
    except Exception as e:
        status(STATE.get('task','unknown'),STATE.get('stage','unknown'),'failed',error=str(e),traceback=traceback.format_exc())
        write(ROOT/'FAILED.json',dict(STATE))
        raise

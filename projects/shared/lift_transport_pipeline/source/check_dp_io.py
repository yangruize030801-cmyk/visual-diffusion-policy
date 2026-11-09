import os,sys,json,subprocess
from pathlib import Path
ROOT=Path('/home/yrz/lift_transport_visual');sys.path.insert(0,str(ROOT/'source'))
from run_pipeline import ENV,PY
os.environ.update(ENV)
import h5py,numpy as np
from omegaconf import OmegaConf
for task in ['lift','transport']:
    folder=ROOT/task/'preflight/dp_io'
    train=folder/'data';train.mkdir(parents=True,exist_ok=True)
    c=OmegaConf.load(ROOT/task/'config/dp.yaml')
    if task=='lift':
        with h5py.File(ROOT/'lift/data/image/smoke1.hdf5','r') as f:
            g=f['data/demo_0'];o=g['obs']
            state=np.concatenate([o[k][()] for k in ['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos']],1).astype(np.float32)
            action=g['actions'][()].astype(np.float32)
            images=np.concatenate([o[k][()].transpose(0,3,1,2) for k in ['agentview_image','robot0_eye_in_hand_image']],1)
    else:
        # This isolated synthetic sample only checks 18D/14D training and storage.
        rng=np.random.RandomState(42)
        state=rng.uniform(-1,1,(16,18)).astype(np.float32)
        action=rng.uniform(-1,1,(16,14)).astype(np.float32)
        images=rng.randint(0,256,(16,6,96,96),dtype=np.uint8)
    for name,array in [('states',state),('actions',action),('images',images),('traj_lengths',np.array([len(state)],np.int64))]:np.save(train/(name+'.npy'),array)
    c.train_dataset_path=str(train);c.logdir=str(folder/'run');c.train.n_epochs=1;c.train.save_model_freq=1
    c.train.batch_size=4
    cfg=folder/'config.yaml';OmegaConf.save(c,cfg)
    for epochs in [1,2]:
        cmd=[PY,str(ROOT/'code/dppo/script/run.py'),'--config-dir='+str(folder),'--config-name=config','train.n_epochs='+str(epochs)]
        r=subprocess.run(cmd,env=ENV,cwd=ROOT/'source')
        if r.returncode:sys.exit(r.returncode)
    status=json.loads((folder/'run/STATUS.json').read_text())
    if status['epoch']!=2 or status['state']!='complete':raise RuntimeError('DP resume did not finish epoch two')
    (folder/'IO_RESUME_PASSED.json').write_text(json.dumps({'state':'passed','task':task,'kind':'integration_smoke_only','mmap_images':True,'one_epoch_saved':True,'resume_completed_epoch_two':True,'final_loss':status['mean_loss']},indent=2)+'\n')
    print('DP_IO_RESUME_PASSED',task,flush=True)

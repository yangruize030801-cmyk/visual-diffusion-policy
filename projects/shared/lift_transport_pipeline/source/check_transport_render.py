import sys,subprocess,json,time
from pathlib import Path
import h5py,numpy as np
sys.path.insert(0,'/home/yrz/lift_transport_visual/source')
from run_pipeline import ENV,PY
root=Path('/home/yrz/lift_transport_visual/transport')
cmd=['/home/yrz/Transport/work/envs/dsrl39/bin/python', '-u', '/home/yrz/lift_transport_visual/source/dataset_states_to_obs.py', '--dataset', '/home/yrz/lift_transport_visual/transport/data/raw/demo_v141.hdf5', '--output_name', '/home/yrz/lift_transport_visual/transport/data/image/smoke1.hdf5', '--done_mode', '2', '--camera_names', 'shouldercamera0', 'shouldercamera1', '--camera_height', '96', '--camera_width', '96', '--exclude-next-obs', '--compress', '--n', '1']
with open(root/'logs/render_smoke.log','ab',buffering=0) as f:
 result=subprocess.run(cmd,env=ENV,stdout=f,stderr=f)
if result.returncode:raise RuntimeError('Transport render smoke failed')
path=root/'data/image/smoke1.hdf5'
with h5py.File(path,'r') as f:
 g=f['data/demo_0'];n=g['actions'].shape[0]
 if g['actions'].shape!=(n,14):raise RuntimeError('wrong action shape')
 for k in ['shouldercamera0_image','shouldercamera1_image']:
  im=g['obs'][k][()]
  if im.shape!=(n,96,96,3) or im.dtype!=np.uint8 or int(im.max())==int(im.min()):raise RuntimeError('blank or invalid '+k)
 for i in [0,1]:
  for k,d in [('eef_pos',3),('eef_quat',4),('gripper_qpos',2)]:
   if g['obs'][f'robot{i}_{k}'].shape!=(n,d):raise RuntimeError('proprioception shape')
report={'state':'complete','demos':1,'transitions':n,'cameras':['shouldercamera0','shouldercamera1'],'image_shape':[96,96,3],'action_dim':14,'nonblank_images':True,'finished_unix':time.time()}
(root/'logs/render_smoke.done.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)

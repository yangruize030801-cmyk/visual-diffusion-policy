import argparse, copy, json
from pathlib import Path
from omegaconf import OmegaConf
p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--root',required=True);a=p.parse_args()
root=Path(a.root);cfgdir=root/'config';cfgdir.mkdir(exist_ok=True)
lift=a.task=='lift';dim=9 if lift else 18;adim=7 if lift else 14;horizon=4 if lift else 8
cams=['agentview_image','robot0_eye_in_hand_image'] if lift else ['shouldercamera0_image','shouldercamera1_image']
keys=[f'robot{i}_{k}' for i in range(1 if lift else 2) for k in ['eef_pos','eef_quat','gripper_qpos']]
c=OmegaConf.load('/home/yrz/square_visual_dp_dsrl/config/square_dual_rgb_pretrain.yaml')
c._target_='train_dp.TrainDiffusionAgent';c.name=a.task+'_dual_rgb_pretrain';c.env=a.task+'_dual_rgb'
c.logdir=str(root/'runs/dp');c.train_dataset_path=str(root/'data/processed/train')
c.obs_dim=dim;c.action_dim=adim;c.horizon_steps=horizon;c.shape_meta.obs.state.shape=[dim];c.shape_meta.action.shape=[adim]
c.train_dataset._target_='mmap_dataset.MmapSequenceDataset';c.train_dataset.device='cpu'
# Retain the 512-wide visual architecture used by Can and Square.
OmegaConf.save(c,cfgdir/'dp.yaml')
d=OmegaConf.load('/home/yrz/visual_dsrl_na/source/visual_dsrl_can_125k.yaml')
d.task=a.task;d.camera_keys=cams;d.obs_dim=dim;d.encoded_dim=256+dim;d.action_dim=adim;d.act_steps=horizon
d.base_policy_path=str(root/'runs/dp/checkpoint/state_2000.pt');d.base_policy_sha256='pending_dp_training'
d.robomimic_env_cfg_path=str(cfgdir/'env.json');d.normalization_path=str(root/'data/processed/normalization.npz')
d.env.low_dim_keys=keys;d.env.image_keys=cams;d.env.max_episode_steps=300 if lift else 800
d.shape_meta.obs.state.shape=[dim];d.shape_meta.action.shape=[adim];d.model.network.cond_dim=dim
OmegaConf.save(d,cfgdir/'dsrl.yaml')
print('CONFIGURED',a.task,'state',dim,'action',adim,'chunk',horizon,'cameras',cams,flush=True)

from pathlib import Path
import numpy as np
import torch
from agent.dataset.sequence import StitchedSequenceDataset, Batch

class MmapSequenceDataset(StitchedSequenceDataset):
    """Use the upstream chunk indices with images mapped from disk."""
    def __init__(self,dataset_path,horizon_steps=4,cond_steps=1,img_cond_steps=1,max_n_episodes=10000,use_img=True,device='cpu'):
        if device!='cpu':raise ValueError('memory mapped dataset must stay on CPU')
        self.device='cpu';self.horizon_steps=int(horizon_steps);self.cond_steps=int(cond_steps);self.img_cond_steps=int(img_cond_steps)
        self.use_img=bool(use_img);self.dataset_path=dataset_path
        p=Path(dataset_path)
        lengths=np.load(p/'traj_lengths.npy')[:max_n_episodes]
        total=int(lengths.sum())
        self.indices=self.make_indices(lengths,self.horizon_steps)
        self.states=torch.from_numpy(np.load(p/'states.npy')[:total].copy())
        self.actions=torch.from_numpy(np.load(p/'actions.npy')[:total].copy())
        self.images=np.load(p/'images.npy',mmap_mode='r')
        print(f'DATASET steps={total} episodes={len(lengths)} image_bytes={self.images.nbytes} samples={len(self.indices)}',flush=True)
    def __getitem__(self,idx):
        start,before=self.indices[idx]
        stateids=[start-before+max(before-t,0) for t in reversed(range(self.cond_steps))]
        imageids=[start-before+max(before-t,0) for t in reversed(range(self.img_cond_steps))]
        cond={'state':self.states[stateids]}
        if self.use_img:cond['rgb']=torch.from_numpy(np.array(self.images[imageids],copy=True))
        return Batch(self.actions[start:start+self.horizon_steps],cond)

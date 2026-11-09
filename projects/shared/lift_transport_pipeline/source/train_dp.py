import json, logging, os, random, time
from pathlib import Path
import numpy as np
import torch
from agent.pretrain.train_diffusion_agent import TrainDiffusionAgent as Upstream
from agent.pretrain.train_agent import batch_to_device

class TrainDiffusionAgent(Upstream):
    """Same upstream updates, with atomic checkpoints and resume state."""
    def save_model(self):
        p=Path(self.checkpoint_dir)/f'state_{self.epoch}.pt'
        tmp=p.with_suffix('.pt.tmp')
        torch.save({'epoch':self.epoch,'model':self.model.state_dict(),'ema':self.ema_model.state_dict()},tmp)
        os.replace(tmp,p)
        nr=np.random.get_state()
        state={'epoch':self.epoch,'cnt_batch':self.cnt_batch,'model':self.model.state_dict(),'ema':self.ema_model.state_dict(),'optimizer':self.optimizer.state_dict(),'scheduler':self.lr_scheduler.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'python_rng':random.getstate(),'numpy_rng':(nr[0],nr[1].tolist(),int(nr[2]),int(nr[3]),float(nr[4]))}
        resume=Path(self.logdir)/'TRAIN_STATE.pt'
        torch.save(state,str(resume)+'.tmp');os.replace(str(resume)+'.tmp',resume)
        print(f'CHECKPOINT epoch={self.epoch} path={p}',flush=True)
    def run(self):
        resume=Path(self.logdir)/'TRAIN_STATE.pt'
        start=1;self.cnt_batch=0
        if resume.exists():
            state=torch.load(resume,map_location='cpu',weights_only=True)
            self.model.load_state_dict(state['model']);self.ema_model.load_state_dict(state['ema'])
            self.optimizer.load_state_dict(state['optimizer']);self.lr_scheduler.load_state_dict(state['scheduler'])
            self.cnt_batch=int(state['cnt_batch']);start=int(state['epoch'])+1
            random.setstate(state['python_rng'])
            nr=state['numpy_rng'];np.random.set_state((nr[0],np.asarray(nr[1],np.uint32),nr[2],nr[3],nr[4]))
            torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
            del state
            print(f'RESUME next_epoch={start}',flush=True)
        for self.epoch in range(start,self.n_epochs+1):
            began=time.time();losses=[]
            for batch in self.dataloader_train:
                batch=batch_to_device(batch)
                self.model.train();loss=self.model.loss(*batch)
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite DP loss')
                loss.backward();losses.append(loss.item())
                self.optimizer.step();self.optimizer.zero_grad()
                if self.cnt_batch%self.update_ema_freq==0:self.step_ema()
                self.cnt_batch+=1
            self.lr_scheduler.step()
            if self.epoch%self.save_model_freq==0 or self.epoch==self.n_epochs:self.save_model()
            status={'state':'training' if self.epoch<self.n_epochs else 'complete','epoch':self.epoch,'target_epochs':int(self.n_epochs),'mean_loss':float(np.mean(losses)),'epoch_seconds':time.time()-began,'updated_unix':time.time()}
            p=Path(self.logdir)/'STATUS.json';p.with_suffix('.json.tmp').write_text(json.dumps(status,indent=2)+'\n');os.replace(p.with_suffix('.json.tmp'),p)
            print('DP_PROGRESS '+json.dumps(status),flush=True)

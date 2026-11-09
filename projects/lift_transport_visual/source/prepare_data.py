import argparse, hashlib, json, os, random
from pathlib import Path
import h5py
import numpy as np

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',choices=['lift','transport'],required=True)
    p.add_argument('--root',required=True)
    a=p.parse_args(); root=Path(a.root)
    for gate in ['preflight/interface_fixture/checks/preflight_report.json','preflight/dp_io/IO_RESUME_PASSED.json','preflight/eval_route/results/PAIRED_AUDIT.json']:
        report=json.loads((root/gate).read_text())
        if report['state']!='passed':raise RuntimeError('compatibility gate not passed: '+gate)
    images=root/'data/image/dual_rgb.hdf5'
    out=root/'data/processed'
    cameras=['agentview_image','robot0_eye_in_hand_image'] if a.task=='lift' else ['shouldercamera0_image','shouldercamera1_image']
    state_keys=[f'robot{i}_{k}' for i in range(1 if a.task=='lift' else 2) for k in ['eef_pos','eef_quat','gripper_qpos']]
    dim=9 if a.task=='lift' else 18
    actiondim=7 if a.task=='lift' else 14
    complete=out/'CONVERSION_COMPLETE.json'
    if complete.exists():
        report=json.loads(complete.read_text())
        if report['task']!=a.task or report['num_demos']!=200:raise RuntimeError('invalid conversion manifest')
        print('CONVERSION_ALREADY_COMPLETE',a.task,flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    with h5py.File(images,'r') as f:
        names=sorted(f['data'],key=lambda n:int(n.split('_')[-1]))
        if len(names)!=200:raise RuntimeError(f'expected 200 demonstrations, found {len(names)}')
        meta=json.loads(f['data'].attrs['env_args'])
        expected='Lift' if a.task=='lift' else 'TwoArmTransport'
        if meta['env_name']!=expected:raise RuntimeError(meta['env_name'])
        if meta['env_kwargs']['camera_names']!=[k[:-6] for k in cameras]:raise RuntimeError('camera order')
        indices=list(range(200));random.Random(42).shuffle(indices);val=set(indices[:20])
        splits={'train':[n for i,n in enumerate(names) if i not in val], 'val':[n for i,n in enumerate(names) if i in val]}
        # Normalize using training trajectories only.
        states=[];actions=[]
        for n in splits['train']:
            g=f['data'][n]
            states.append(np.concatenate([np.asarray(g['obs'][k],np.float32) for k in state_keys],axis=1))
            actions.append(np.asarray(g['actions'],np.float32))
        st=np.concatenate(states);ac=np.concatenate(actions)
        if st.shape[1]!=dim or ac.shape[1]!=actiondim:raise RuntimeError((st.shape,ac.shape))
        norm={'obs_min':st.min(0),'obs_max':st.max(0),'action_min':ac.min(0),'action_max':ac.max(0)}
        np.savez(out/'normalization.npz',**norm)
        del states,actions,st,ac
        reports={}
        for split,ns in splits.items():
            dest=out/split;dest.mkdir(exist_ok=True)
            lengths=np.asarray([f['data'][n]['actions'].shape[0] for n in ns],np.int64)
            total=int(lengths.sum())
            shape_info={'states':((total,dim),np.float32),'actions':((total,actiondim),np.float32),'images':((total,6,96,96),np.uint8)}
            arrays={k:np.lib.format.open_memmap(dest/(k+'.npy'),mode='w+',dtype=dt,shape=sh) for k,(sh,dt) in shape_info.items()}
            cursor=0
            for n in ns:
                g=f['data'][n];obs=g['obs'];count=g['actions'].shape[0]
                st=np.concatenate([np.asarray(obs[k],np.float32) for k in state_keys],1)
                ac=np.asarray(g['actions'],np.float32)
                if st.shape!=(count,dim) or ac.shape!=(count,actiondim):raise RuntimeError(n)
                arrays['states'][cursor:cursor+count]=2*(st-norm['obs_min'])/(norm['obs_max']-norm['obs_min']+1e-6)-1
                arrays['actions'][cursor:cursor+count]=2*(ac-norm['action_min'])/(norm['action_max']-norm['action_min']+1e-6)-1
                for i,k in enumerate(cameras):
                    im=np.asarray(obs[k])
                    if im.shape!=(count,96,96,3) or im.dtype!=np.uint8:raise RuntimeError((n,k,im.shape,im.dtype))
                    arrays['images'][cursor:cursor+count,3*i:3*i+3]=im.transpose(0,3,1,2)
                cursor+=count
            for v in arrays.values():v.flush()
            np.save(dest/'traj_lengths.npy',lengths)
            reports[split]={'demos':ns,'transitions':total,'shapes':{k:list(v.shape) for k,v in arrays.items()}}
            del arrays
            print('CONVERTED',a.task,split,total,flush=True)
        report={'status':'complete','task':a.task,'num_demos':200,'train_demos':180,'val_demos':20,'seed':42,'source_hdf5':str(images),'source_sha256':digest(images),'state_keys':state_keys,'image_keys':cameras,'state_dim':dim,'action_dim':actiondim,'object_state_excluded':True,'normalization_sha256':digest(out/'normalization.npz'),'splits':reports}
        complete.write_text(json.dumps(report,indent=2)+'\n')
        (root/'config').mkdir(exist_ok=True)
        (root/'config/env.json').write_text(json.dumps(meta,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__': main()

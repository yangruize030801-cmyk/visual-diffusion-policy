import argparse, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from stable_baselines3 import DSRL
from functools import partial
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from visual_dsrl_env import make_visual_robomimic_env, EncodedVisualVecEnvWrapper
from visual_dsrl_policy import load_encoded_visual_policy
from train_visual_dsrl import atomic_json, validate_contract, file_sha256

def make_eval_env(cfg, seed):
    random.seed(seed);np.random.seed(seed)
    return Monitor(make_visual_robomimic_env(cfg))

def evaluate(cfg,mode,out,modelpath,nenv=10,quota=20):
    out=Path(out)
    target=nenv*quota
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    raw=SubprocVecEnv([partial(make_eval_env,cfg,42+i) for i in range(nenv)])
    env=None
    try:
        policy=load_encoded_visual_policy(cfg)
        env=EncodedVisualVecEnvWrapper(raw,policy,cfg.encoded_dim,cfg.act_steps,cfg.action_dim,cfg.train.action_magnitude,action_input_mode='physical')
        model=None
        if mode=='dsrl':
            model=DSRL.load(str(modelpath),env=env,device=str(cfg.device),diffusion_act_dim=(int(cfg.act_steps),int(cfg.action_dim)))
            model.diffusion_policy=policy
            model.policy.set_training_mode(False)
        env.seed(42)
        obs=env.reset();counts=np.zeros(nenv,dtype=np.int64)
        success=np.zeros(nenv,dtype=bool);reward_sum=np.zeros(nenv);episodes=[]
        gen=torch.Generator(device=policy.device);gen.manual_seed(12345)
        limit=math.ceil(int(cfg.env.max_episode_steps)/int(cfg.act_steps))*quota+quota
        decodes=0
        with torch.no_grad():
            for step in range(limit):
                if mode=='dp':
                    noise=torch.randn((nenv,int(cfg.act_steps),int(cfg.action_dim)),generator=gen,device=policy.device)
                else:
                    noise,_=model.predict(obs,deterministic=True)
                    noise=np.asarray(noise).reshape(nenv,int(cfg.act_steps),int(cfg.action_dim))
                # Both algorithms decode once here, then forward physical DP actions.
                physical=policy(obs,noise,return_numpy=True).reshape(nenv,-1)
                decodes+=1
                obs,reward,done,infos=env.step(physical)
                if env.action_decode_count!=0:raise RuntimeError('unexpected wrapper decode')
                if not np.array_equal(env.last_forwarded_physical_actions,physical):raise RuntimeError('physical forwarding changed the action')
                success|=np.asarray([bool(i.get('is_success',False)) for i in infos])
                reward_sum+=np.asarray(reward)
                for i in range(nenv):
                    if done[i]:
                        if counts[i]<quota:
                            episodes.append({'env_index':i,'episode_index_within_worker':int(counts[i]),'success':bool(success[i]),'episode_reward':float(reward_sum[i]),'atomic_steps':int(infos[i]['episode_atomic_steps']),'initial_state_sha256':infos[i]['initial_state_sha256']})
                            counts[i]+=1
                        success[i]=False;reward_sum[i]=0
                if step%25==0:
                    atomic_json(out/(mode+'_STATUS.json'),{'state':'evaluating','mode':mode,'chunk_steps':step+1,'episodes':len(episodes),'successes':sum(e['success'] for e in episodes),'updated_unix':time.time()})
                    print(f'EVAL {cfg.task} {mode} chunk={step+1} episodes={len(episodes)}/200',flush=True)
                if np.all(counts==quota):break
        if len(episodes)!=target or not np.all(counts==quota):raise RuntimeError(f'wrong number of episodes: {counts.tolist()}')
        successes=sum(e['success'] for e in episodes)
        result={'state':'complete','task':str(cfg.task),'mode':mode,'algorithm':'visual_dp' if mode=='dp' else 'visual_dsrl_na','seed':42,'baseline_noise_seed':12345,'n_envs':nenv,'episodes_per_worker':quota,'num_episodes':target,'evaluation_protocol':'formal_200' if target==200 else 'smoke','successes':successes,'success_rate':successes/target,'avg_episode_reward':float(np.mean([e['episode_reward'] for e in episodes])),'max_episode_steps':int(cfg.env.max_episode_steps),'act_steps':int(cfg.act_steps),'action_dim':int(cfg.action_dim),'state_dim':int(cfg.obs_dim),'image_keys':list(cfg.env.image_keys),'low_dim_keys':list(cfg.env.low_dim_keys),'object_state_excluded':True,'ddim_steps':int(cfg.model.ddim_steps),'action_contract':{'caller_dp_decodes_per_chunk':1,'caller_dp_decode_calls':decodes,'wrapper_dp_decode_calls':env.action_decode_count,'physical_action_forwarding_verified':True},'deterministic_dsrl_actor':mode=='dsrl','base_policy_path':str(cfg.base_policy_path),'base_policy_sha256':file_sha256(cfg.base_policy_path),'model_path':str(modelpath) if mode=='dsrl' else None,'model_sha256':file_sha256(modelpath) if mode=='dsrl' else None,'episodes':episodes,'finished_unix':time.time()}
        atomic_json(out/('visual_'+mode+'_result.json'),result)
        print('EVAL_RESULT '+json.dumps({k:result[k] for k in ['task','mode','num_episodes','successes','success_rate']}),flush=True)
        return result
    finally:
        if env is not None:env.close()
        else:raw.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--mode',choices=['dp','dsrl'],required=True);p.add_argument('--output-dir',required=True);p.add_argument('--model');p.add_argument('--n-envs',type=int,default=10);p.add_argument('--episodes-per-worker',type=int,default=20)
    a=p.parse_args();cfg=OmegaConf.load(a.config);OmegaConf.resolve(cfg);validate_contract(cfg)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    name=out/('visual_'+a.mode+'_result.json')
    if name.exists():raise RuntimeError('refusing to overwrite evaluation')
    result=evaluate(cfg,a.mode,out,a.model,a.n_envs,a.episodes_per_worker)
    if a.mode=='dsrl':
        baseline=json.loads((out/'visual_dp_result.json').read_text())
        def keymap(r):
            return {(e['env_index'],e['episode_index_within_worker']):e['initial_state_sha256'] for e in r['episodes']}
        if baseline['base_policy_sha256']!=result['base_policy_sha256'] or keymap(baseline)!=keymap(result):
            raise RuntimeError('paired evaluation checkpoints or initial states differ')
        atomic_json(out/'PAIRED_AUDIT.json',{'state':'passed','initial_states_compared':result['num_episodes'],'same_base_policy_sha256':True,'same_initial_state_per_episode':True,'both_wrappers_decode_zero_times':True})
if __name__=='__main__':main()

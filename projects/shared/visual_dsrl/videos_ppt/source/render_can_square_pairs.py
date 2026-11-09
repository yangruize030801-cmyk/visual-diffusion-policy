"""Record verified visual DP failure / visual DSRL success examples for slide 12."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

SOURCE = Path('/home/yrz/visual_dsrl_na/source')
ROOT = Path('/home/yrz/visual_dsrl_na/comparisons_ppt_20261108')
os.environ.update({
    'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl', 'MPLBACKEND': 'Agg',
    'MUJOCO_PY_MUJOCO_PATH': '/home/yrz/.mujoco/mujoco210',
    'LD_LIBRARY_PATH': '/home/yrz/.mujoco/mujoco210/bin:/usr/lib/wsl/lib:/usr/lib/nvidia:' + os.environ.get('LD_LIBRARY_PATH', ''),
    'D4RL_SUPPRESS_IMPORT_ERROR': '1', 'WANDB_MODE': 'disabled',
    'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
})
os.environ['PATH'] = '/home/yrz/Transport/work/envs/dsrl39/bin:' + os.environ['PATH']
sys.path[:0] = [str(SOURCE), str(SOURCE / 'dppo'), str(SOURCE / 'stable-baselines3')]
import imageio.v2 as imageio
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont
import torch
from stable_baselines3 import DSRL
from train_visual_dsrl import atomic_json, file_sha256, validate_contract
from visual_dsrl_env import make_visual_robomimic_env
from visual_dsrl_policy import load_encoded_visual_policy


def require(value, message):
    if not value:
        raise RuntimeError(message)


def record(task, mode, cfg, policy, model, index, output):
    seed = 42 + index
    path = output / f'{task}_seed{seed}_{mode}.mp4'
    metadata = path.with_suffix('.json')
    if metadata.exists():
        result = json.loads(metadata.read_text())
        require(result['base_policy_sha256'] == file_sha256(cfg.base_policy_path), 'old DP hash differs')
        require(result['video_sha256'] == file_sha256(path), 'old video hash differs')
        return result
    require(not path.exists(), 'existing partial output requires inspection')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    env = make_visual_robomimic_env(cfg)
    raw = env.env.env
    sim = raw.env.sim
    original_step = env.env.step
    actions, noises, chunks = [], [], []
    decodes = [0]
    hook = policy.base_policy.register_forward_hook(lambda *args: decodes.__setitem__(0, decodes[0] + 1))
    writer = None
    frames = 0
    success = False
    total_reward = 0.0
    start = time.time()
    generator = torch.Generator(device=policy.device).manual_seed(12345)
    try:
        observation, _ = env.reset(seed=seed)
        initial = sim.get_state().flatten().copy()
        writer = imageio.get_writer(path, fps=20, codec='libx264', quality=7, macro_block_size=16)

        def capture():
            nonlocal frames
            frame = np.asarray(raw.render(mode='rgb_array', height=512, width=512, camera_name='agentview'))
            require(frame.shape == (512, 512, 3), 'unexpected RGB frame')
            writer.append_data(frame)
            frames += 1

        def step(action):
            result = original_step(action)
            actions.append(np.asarray(action, dtype=np.float32).copy())
            capture()
            return result

        capture()
        require(np.array_equal(initial, sim.get_state().flatten()), 'render changed initial state')
        env.env.step = step
        with torch.no_grad():
            for _ in range(75):
                batch = {key: value[None] for key, value in observation.items()}
                require(batch['rgb'].shape == (1, 1, 6, 96, 96), 'wrong visual input')
                require(batch['state'].shape == (1, 1, 9), 'wrong proprioceptive input')
                encoded = policy.encode_observation(batch)
                if mode == 'dp':
                    # Preserve the selected worker's Gaussian-noise stream from the 10-env protocol.
                    noise = torch.randn((10, 4, 7), generator=generator, device=policy.device)[index:index+1]
                else:
                    noise, _ = model.predict(encoded, deterministic=True)
                    noise = np.asarray(noise, dtype=np.float32).reshape(1, 4, 7)
                before = decodes[0]
                physical = policy(encoded, noise, return_numpy=True)
                require(decodes[0] == before + 1, 'DP decode count mismatch')
                n_actions = len(actions)
                observation, reward, terminated, truncated, info = env.step(physical[0])
                require(np.array_equal(np.asarray(actions[n_actions:]), physical[0, :len(actions)-n_actions]), 'forwarded actions differ')
                require(decodes[0] == before + 1, 'environment performed additional decoding')
                noises.append(np.asarray(noise.cpu() if torch.is_tensor(noise) else noise)[0])
                chunks.append(physical[0])
                success |= bool(info.get('is_success', False))
                total_reward += float(reward)
                if terminated or truncated:
                    break
        require(len(actions) == 300 and frames == 301 and decodes[0] == 75, 'incomplete trajectory')
    finally:
        env.env.step = original_step
        hook.remove()
        if writer is not None:
            writer.close()
        close = getattr(raw, 'close', None) or getattr(raw.env, 'close', None)
        if close is not None:
            close()
    trace = path.with_suffix('.npz')
    np.savez_compressed(trace, initial_state=initial, actor_noise=np.asarray(noises), dp_chunks=np.asarray(chunks), executed_actions=np.asarray(actions))
    result = dict(task=task, mode=mode, seed=seed, success=success, reward=total_reward,
                  initial_state_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                  base_policy_sha256=file_sha256(cfg.base_policy_path),
                  frames=frames, atomic_steps=len(actions), dp_decodes=decodes[0],
                  video=str(path), video_sha256=file_sha256(path), trace=str(trace),
                  policy_input='dual_rgb_and_9d_proprioception_no_object_state',
                  elapsed_seconds=time.time()-start)
    atomic_json(metadata, result)
    print('RECORDED ' + json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['can', 'square'], required=True)
    args = parser.parse_args()
    task = args.task
    output = ROOT / task
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((Path('/home/yrz/visual_dsrl_na/eval/visual_dp_dsrl_200_20260929') / task / 'paired_summary.json').read_text())
    cfg = OmegaConf.load(summary['config_path'])
    OmegaConf.resolve(cfg)
    validate_contract(cfg)
    require(file_sha256(cfg.base_policy_path) == summary['base_policy_sha256'], 'DP hash differs')
    require(file_sha256(summary['model_path']) == summary['model_sha256'], 'DSRL hash differs')
    policy = load_encoded_visual_policy(cfg)
    model = DSRL.load(summary['model_path'], device=cfg.device, diffusion_act_dim=(4, 7))
    model.diffusion_policy = policy
    model.policy.set_training_mode(False)
    require(model.num_timesteps == 125000, 'incorrect model checkpoint')
    candidates = [0, 4, 5, 8, 1, 2, 3, 6, 7, 9] if task == 'can' else [8, 0, 1, 2, 3, 4, 5, 6, 7, 9]
    for index in candidates:
        dp = record(task, 'dp', cfg, policy, model, index, output)
        if dp['success']:
            continue
        dsrl = record(task, 'dsrl', cfg, policy, model, index, output)
        require(dp['initial_state_sha256'] == dsrl['initial_state_sha256'], 'initial state mismatch')
        if not dsrl['success']:
            continue
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
        readers = [imageio.get_reader(x['video']) for x in [dp, dsrl]]
        pair_path = output / f'{task}_same_initial_dp_fail_dsrl_success.mp4'
        with imageio.get_writer(pair_path, fps=20, codec='libx264', quality=7, macro_block_size=16) as writer:
            for i in range(301):
                canvas = Image.new('RGB', (1024, 512))
                for j, reader in enumerate(readers):
                    canvas.paste(Image.fromarray(reader.get_data(i)), (j*512, 0))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((0, 0, 1023, 33), fill=(12,16,24))
                draw.text((9, 4), 'DP | FAIL', font=font, fill='white')
                draw.text((521, 4), 'DP+DSRL | SUCCESS', font=font, fill='white')
                writer.append_data(np.asarray(canvas))
        for reader in readers:
            reader.close()
        atomic_json(output / 'COMPLETED.json', dict(state='passed', task=task, seed=42+index,
                    same_initial_state_verified=True, dp=dp, dsrl=dsrl, pair_video=str(pair_path),
                    pair_video_sha256=file_sha256(pair_path), frames=301, fps=20,
                    model_path=summary['model_path'], model_sha256=summary['model_sha256'],
                    scope='selected_qualitative_example_not_an_estimate_of_success_rate'))
        print('PAIRED_COMPARISON_PASSED', task, pair_path, flush=True)
        return
    raise RuntimeError('No verified DP failure / DSRL success found in candidate seeds')


if __name__ == '__main__':
    main()

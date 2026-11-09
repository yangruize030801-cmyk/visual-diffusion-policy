"""Fresh complete visual-policy trajectories for the existing presentation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

SOURCE = Path('/home/yrz/visual_dsrl_na/source')
ROOT = Path('/home/yrz/visual_dsrl_na/videos_ppt')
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


def inspect_video(path, expected_frames):
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
               '-show_entries', 'stream=width,height,nb_read_frames,avg_frame_rate',
               '-of', 'json', str(path)]
    stream = json.loads(subprocess.check_output(command, text=True))['streams'][0]
    require(int(stream['nb_read_frames']) == expected_frames, 'frame count mismatch')
    require((int(stream['width']), int(stream['height'])) == (512, 512), 'video size mismatch')
    require(stream['avg_frame_rate'] == '20/1', 'video FPS mismatch')
    reader = imageio.get_reader(path)
    try:
        for index in [0, expected_frames // 2, expected_frames - 1]:
            frame = reader.get_data(index)
            require(frame.shape == (512, 512, 3) and frame.std() > 1, 'blank frame')
    finally:
        reader.close()
    return {'path': str(path), 'sha256': file_sha256(path), 'bytes': path.stat().st_size,
            'frames': expected_frames, 'fps': 20, 'width': 512, 'height': 512}


def render_rollout(task, cfg, policy, model, directory, index, model_hash, smoke):
    seed = 42 + index
    metadata_path = directory / ('rollout_%02d.json' % (index + 1))
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        require(previous['model_sha256'] == model_hash and previous['seed'] == seed,
                'previous rollout has different provenance')
        require(previous['smoke_only'] == smoke, 'previous rollout scope mismatch')
        inspect_video(Path(previous['video']['path']), previous['video']['frames'])
        require(file_sha256(previous['video']['path']) == previous['video']['sha256'], 'video hash mismatch')
        require(file_sha256(previous['trace']['path']) == previous['trace']['sha256'], 'trace hash mismatch')
        return previous
    video_path = directory / ('rollout_%02d.mp4' % (index + 1))
    require(not video_path.exists(), 'partial rollout needs inspection: ' + str(video_path))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    env = make_visual_robomimic_env(cfg)
    raw = env.env.env
    sim = raw.env.sim
    original_step = env.env.step
    actions, noises, chunks = [], [], []
    decode_count = [0]
    hook = policy.base_policy.register_forward_hook(lambda *args: decode_count.__setitem__(0, decode_count[0] + 1))
    writer = None
    frames = 0
    success = False
    total_reward = 0.0
    started = time.time()
    try:
        observation, _ = env.reset(seed=seed)
        initial_state = sim.get_state().flatten().copy()
        writer = imageio.get_writer(video_path, fps=20, codec='libx264', quality=7,
                                    macro_block_size=16)

        def capture():
            nonlocal frames
            frame = np.asarray(raw.render(mode='rgb_array', height=512, width=512, camera_name='agentview'))
            require(frame.shape == (512, 512, 3), 'unexpected render shape')
            writer.append_data(frame)
            frames += 1

        def recording_step(action):
            result = original_step(action)
            actions.append(np.asarray(action, dtype=np.float32).copy())
            capture()
            return result

        capture()
        require(np.array_equal(initial_state, sim.get_state().flatten()), 'render changed simulator state')
        env.env.step = recording_step
        max_chunks = 1 if smoke else int(np.ceil(cfg.env.max_episode_steps / cfg.act_steps))
        with torch.no_grad():
            for _ in range(max_chunks):
                batch = {key: value[None] for key, value in observation.items()}
                require(set(batch) == {'rgb', 'state'}, 'unexpected policy observation keys')
                require(batch['rgb'].shape == (1, 1, 6, 96, 96), 'wrong policy RGB shape')
                require(batch['state'].shape == (1, 1, 9), 'wrong policy state shape')
                encoded = policy.encode_observation(batch)
                require(encoded.shape == (1, 265), 'wrong encoded observation shape')
                noise, _ = model.predict(encoded, deterministic=True)
                noise = np.asarray(noise, dtype=np.float32).reshape(1, 4, 7)
                before_decode = decode_count[0]
                physical = policy(encoded, noise, return_numpy=True)
                require(decode_count[0] == before_decode + 1, 'not exactly one DP decode')
                require(np.isfinite(physical).all(), 'nonfinite action')
                before_action = len(actions)
                observation, reward, terminated, truncated, info = env.step(physical[0])
                executed = np.asarray(actions[before_action:])
                require(np.array_equal(executed, physical[0, :len(executed)]), 'executed normalized actions differ')
                require(decode_count[0] == before_decode + 1, 'environment performed extra DP decode')
                noises.append(noise[0])
                chunks.append(physical[0])
                success |= bool(info.get('is_success', False))
                total_reward += float(reward)
                if terminated or truncated:
                    break
        require(frames == len(actions) + 1, 'frame/action mismatch')
        require(decode_count[0] == len(chunks), 'decode/chunk mismatch')
        require(len(actions) == (4 if smoke else 300), 'incomplete rollout')
    finally:
        env.env.step = original_step
        hook.remove()
        if writer is not None:
            writer.close()
        close = getattr(raw, 'close', None) or getattr(raw.env, 'close', None)
        if close is not None:
            close()
    trace_path = directory / ('rollout_%02d_actions.npz' % (index + 1))
    np.savez_compressed(trace_path, initial_state=initial_state, actor_noise=np.asarray(noises),
                        dp_chunks=np.asarray(chunks), executed_normalized_actions=np.asarray(actions))
    metadata = {
        'state': 'passed', 'task': task, 'algorithm': 'visual_dp_plus_dsrl_na',
        'rollout_index': index + 1, 'seed': seed, 'smoke_only': smoke,
        'model_sha256': model_hash, 'base_policy_sha256': file_sha256(cfg.base_policy_path),
        'policy_input': 'dual_rgb_plus_9d_proprioception_no_object_state',
        'policy_image_keys': list(cfg.env.image_keys), 'display_camera': 'agentview',
        'deterministic_actor': True, 'success': success, 'reward': total_reward,
        'atomic_steps': len(actions), 'dp_decodes': decode_count[0],
        'one_decode_and_physical_forwarding_verified': True,
        'initial_state_sha256': hashlib.sha256(initial_state.tobytes()).hexdigest(),
        'video': inspect_video(video_path, frames),
        'trace': {'path': str(trace_path), 'sha256': file_sha256(trace_path)},
        'scope': 'fresh_unselected_visualization_separate_from_formal_evaluation',
        'elapsed_seconds': time.time() - started,
    }
    atomic_json(metadata_path, metadata)
    print('ROLLOUT_COMPLETE ' + json.dumps({k: metadata[k] for k in ['task', 'rollout_index', 'success', 'atomic_steps', 'elapsed_seconds']}), flush=True)
    return metadata


def combine(task, results, output):
    require(len(results) == 10, 'combined video needs exactly 10 rollouts')
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    frames = 0
    with imageio.get_writer(output, fps=20, codec='libx264', quality=7, macro_block_size=16) as writer:
        for result in results:
            label = '%s | Visual DP+DSRL | Rollout %02d/10 | %s' % (task.title(), result['rollout_index'], 'SUCCESS' if result['success'] else 'FAILURE')
            reader = imageio.get_reader(result['video']['path'])
            try:
                for frame in reader:
                    canvas = Image.fromarray(frame)
                    draw = ImageDraw.Draw(canvas)
                    draw.rectangle((0, 0, 511, 31), fill=(12, 16, 24))
                    draw.text((7, 5), label, font=font, fill='white')
                    writer.append_data(np.asarray(canvas))
                    frames += 1
            finally:
                reader.close()
    require(frames == 3010, 'wrong combined frame count')
    return inspect_video(output, frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True, choices=['can', 'square'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    task = args.task
    directory = ROOT / ('smoke' if args.smoke else 'results') / task
    directory.mkdir(parents=True, exist_ok=True)
    summary = json.loads((Path('/home/yrz/visual_dsrl_na/eval/visual_dp_dsrl_200_20260929') / task / 'paired_summary.json').read_text())
    cfg = OmegaConf.load(summary['config_path'])
    OmegaConf.resolve(cfg)
    validate_contract(cfg)
    require(cfg.base_policy_path == summary['base_policy_path'], 'base checkpoint path mismatch')
    require(file_sha256(cfg.base_policy_path) == summary['base_policy_sha256'], 'base checkpoint hash mismatch')
    model_hash = file_sha256(summary['model_path'])
    require(model_hash == summary['model_sha256'], 'DSRL checkpoint hash mismatch')
    policy = load_encoded_visual_policy(cfg)
    model = DSRL.load(summary['model_path'], device=cfg.device, diffusion_act_dim=(4, 7))
    model.diffusion_policy = policy
    model.policy.set_training_mode(False)
    require(model.num_timesteps == 125000, 'wrong checkpoint training step')
    require(tuple(model.observation_space.shape) == (265,), 'wrong actor input dimension')
    results = []
    for index in range(1 if args.smoke else 10):
        atomic_json(directory / 'STATUS.json', {'state': 'recording', 'task': task, 'rollouts_completed': len(results), 'active_rollout': index + 1, 'updated_unix': time.time()})
        results.append(render_rollout(task, cfg, policy, model, directory, index, model_hash, args.smoke))
    if args.smoke:
        atomic_json(directory / 'SMOKE_PASSED.json', {'state': 'passed', 'task': task, 'rollout': results[0]})
        return
    output = directory / (task + '_visual_dsrl_10rollouts.mp4')
    combined = combine(task, results, output)
    completion = {'state': 'complete', 'task': task, 'num_rollouts': 10,
                  'successes': sum(r['success'] for r in results),
                  'seeds': list(range(42, 52)), 'no_success_selection': True,
                  'policy_input': 'dual_rgb_plus_9d_proprioception_no_object_state',
                  'model_path': summary['model_path'], 'model_sha256': model_hash,
                  'base_policy_path': cfg.base_policy_path,
                  'base_policy_sha256': summary['base_policy_sha256'],
                  'combined': combined, 'rollouts': results}
    atomic_json(directory / 'COMPLETED.json', completion)
    atomic_json(directory / 'STATUS.json', {'state': 'complete', 'task': task, 'rollouts_completed': 10, 'updated_unix': time.time()})
    print('VIDEO_COMPLETE ' + json.dumps(combined), flush=True)


if __name__ == '__main__':
    main()

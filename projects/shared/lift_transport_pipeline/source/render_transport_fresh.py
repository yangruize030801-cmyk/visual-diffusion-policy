"""Record ten unselected rollouts of the final visual DSRL policy."""
import argparse
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/yrz/lift_transport_visual')
sys.path.insert(0, str(ROOT / 'source'))
from run_pipeline import ENV

os.environ.update(ENV)
os.environ['PATH'] = '/home/yrz/Transport/work/envs/dsrl39/bin:' + os.environ['PATH']
sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'code/dppo'),
                str(ROOT / 'code/stable-baselines3')]

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import DSRL
from train_visual_dsrl import atomic_json, file_sha256, validate_contract
from visual_dsrl_env import make_visual_robomimic_env
from visual_dsrl_policy import load_encoded_visual_policy

VIDEO_CAMERAS = {'lift': ['agentview'],
                 'transport': ['shouldercamera0', 'shouldercamera1']}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def validate_video(path, expected_frames, width=512, height=512, fps=20):
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
               '-count_frames', '-show_entries',
               'stream=width,height,nb_read_frames,avg_frame_rate',
               '-of', 'json', str(path)]
    probe = json.loads(subprocess.check_output(command, text=True))['streams'][0]
    require(int(probe['nb_read_frames']) == expected_frames, 'wrong video frame count')
    require((int(probe['width']), int(probe['height'])) == (width, height),
            'wrong video dimensions')
    numerator, denominator = map(int, probe['avg_frame_rate'].split('/'))
    require(abs(numerator / denominator - fps) < 0.001, 'wrong video FPS')
    reader = imageio.get_reader(path)
    try:
        for index in [0, expected_frames // 2, expected_frames - 1]:
            frame = reader.get_data(index)
            require(frame.shape == (height, width, 3), 'wrong decoded RGB shape')
            require(float(frame.std()) > 1.0, 'blank video frame')
    finally:
        reader.close()
    return {'path': str(path), 'bytes': path.stat().st_size,
            'sha256': file_sha256(path), 'frames': expected_frames,
            'width': width, 'height': height, 'fps': fps,
            'all_frames_decoded_by_ffprobe': True}


class AtomicRecorder:
    """Capture each executed atomic action without changing the policy observation."""
    def __init__(self, env, writer, task):
        self.image_env = env.env
        self.raw = self.image_env.env
        self.original_step = self.image_env.step
        self.writer = writer
        self.cameras = VIDEO_CAMERAS[task]
        self.frames = 0
        self.actions = []
        self.image_env.step = self.step

    def capture(self):
        views = []
        for camera in self.cameras:
            frame = np.asarray(self.raw.render(mode='rgb_array', height=512,
                                              width=512, camera_name=camera))
            require(frame.shape == (512, 512, 3) and frame.dtype == np.uint8,
                    'unexpected rendered frame')
            views.append(frame)
        frame = np.concatenate(views, axis=1)
        self.writer.append_data(frame)
        self.frames += 1

    def step(self, action):
        result = self.original_step(action)
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        self.capture()
        return result

    def detach(self):
        self.image_env.step = self.original_step


def verify_completed(task, cfg, model_path):
    folder = ROOT / task
    completed = json.loads((folder / 'COMPLETED.json').read_text())
    paired = json.loads((folder / 'eval/PAIRED_AUDIT.json').read_text())
    audit = json.loads((folder / 'runs/dsrl/FINAL_AUDIT.json').read_text())
    require(completed['state'] == 'complete', 'task is incomplete')
    require(paired['state'] == 'passed' and paired['initial_states_compared'] == 200,
            'formal paired evaluation has not passed')
    require(audit['audit_state'] == 'passed', 'model artifact audit has not passed')
    require(completed['dp_checkpoint_sha256'] == file_sha256(cfg.base_policy_path),
            'base DP hash mismatch')
    model_hash = file_sha256(model_path)
    require(model_hash == completed['dsrl_model_sha256'] ==
            audit['artifacts']['final_model.zip']['sha256'], 'final model hash mismatch')
    return model_hash


def render_one(task, cfg, model, policy, env, output, index, smoke, model_hash):
    cameras = VIDEO_CAMERAS[task]
    width = 512 * len(cameras)
    seed_base = int(os.environ.get('VIDEO_SEED_BASE', '42'))
    seed = seed_base + index
    video_path = output / ('rollout_%02d.mp4' % (index + 1))
    json_path = output / ('rollout_%02d.json' % (index + 1))
    if json_path.exists():
        old = json.loads(json_path.read_text())
        require(old['model_sha256'] == model_hash and old['seed'] == seed,
                'existing rollout belongs to another model or seed')
        require(old['smoke_only'] == smoke, 'existing rollout scope mismatch')
        require(old.get('display_cameras', [old.get('camera')]) == cameras,
                'existing rollout display layout mismatch')
        validate_video(video_path, old['video']['frames'], width=width)
        require(file_sha256(video_path) == old['video']['sha256'],
                'existing video hash mismatch')
        require(file_sha256(Path(old['trace']['path'])) == old['trace']['sha256'],
                'existing action trace hash mismatch')
        return old
    require(not video_path.exists(), 'partial rollout requires inspection: ' + str(video_path))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    observation, _ = env.reset(seed=seed)
    initial_state = env.env.env.env.sim.get_state().flatten().copy()
    writer = imageio.get_writer(video_path, fps=20, codec='libx264',
                               quality=8, macro_block_size=16)
    recorder = AtomicRecorder(env, writer, task)
    noises, chunks = [], []
    success = False
    reward_total = 0.0
    info = {}
    try:
        recorder.capture()
        require(np.array_equal(initial_state, env.env.env.env.sim.get_state().flatten()),
                'recording changed simulator state')
        max_chunks = 1 if smoke else int(np.ceil(cfg.env.max_episode_steps / cfg.act_steps))
        with torch.no_grad():
            for _ in range(max_chunks):
                batch = {key: value[None] for key, value in observation.items()}
                require(batch['rgb'].shape == (1, 1, 6, 96, 96),
                        'recording altered policy image shape')
                encoded = policy.encode_observation(batch)
                noise, _ = model.predict(encoded, deterministic=True)
                noise = np.asarray(noise, dtype=np.float32).reshape(
                    1, int(cfg.act_steps), int(cfg.action_dim))
                physical = policy(encoded, noise, return_numpy=True)
                require(np.isfinite(physical).all(), 'nonfinite DP action')
                before = len(recorder.actions)
                observation, reward, terminated, truncated, info = env.step(physical[0])
                executed = np.asarray(recorder.actions[before:])
                require(np.array_equal(executed, physical[0, :len(executed)]),
                        'executed physical action differs from caller DP output')
                noises.append(noise[0])
                chunks.append(physical[0])
                reward_total += float(reward)
                success |= bool(info.get('is_success', False))
                if terminated or truncated:
                    break
    finally:
        recorder.detach()
        writer.close()
    atomic_steps = len(recorder.actions)
    require(recorder.frames == atomic_steps + 1, 'frame/action mismatch')
    if not smoke:
        require(atomic_steps == int(cfg.env.max_episode_steps), 'incomplete full episode')
    video = validate_video(video_path, recorder.frames, width=width)
    trace_path = output / ('rollout_%02d_actions.npz' % (index + 1))
    np.savez_compressed(trace_path, initial_state=initial_state,
                        actor_noise=np.asarray(noises), dp_chunks=np.asarray(chunks),
                        executed_normalized_actions=np.asarray(recorder.actions))
    result = {'state': 'passed', 'task': task, 'algorithm': 'visual_dp_plus_dsrl_na',
              'smoke_only': smoke, 'rollout_index': index + 1, 'seed': seed,
              'deterministic_actor': True, 'model_sha256': model_hash,
              'base_policy_sha256': file_sha256(cfg.base_policy_path),
              'display_cameras': cameras, 'policy_image_keys': list(cfg.env.image_keys),
              'policy_image_resolution': [96, 96], 'success': success,
              'reward': reward_total, 'atomic_steps': atomic_steps,
              'initial_state_sha256': info['initial_state_sha256'],
              'one_caller_dp_decode_per_chunk': True, 'physical_forwarding_verified': True,
              'video': video, 'trace': {'path': str(trace_path),
                                      'sha256': file_sha256(trace_path)},
              'scope': 'fresh_unselected_visualization_separate_from_formal_200_evaluation',
              'finished_unix': time.time()}
    atomic_json(json_path, result)
    print('ROLLOUT_COMPLETE ' + json.dumps({key: result[key] for key in
          ['task', 'rollout_index', 'success', 'atomic_steps']}), flush=True)
    return result


def combine(task, results, path):
    require(len(results) == 10, 'combined video must include exactly ten rollouts')
    require(not path.exists(), 'existing aggregate video requires inspection')
    width, height = results[0]['video']['width'], results[0]['video']['height']
    require(all((r['video']['width'], r['video']['height']) == (width, height)
                for r in results), 'inconsistent rollout video dimensions')
    font_path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    font = ImageFont.truetype(str(font_path), 19) if font_path.exists() else ImageFont.load_default()
    total_frames = 0
    with imageio.get_writer(path, fps=20, codec='libx264', quality=8,
                            macro_block_size=16) as writer:
        for result in results:
            label = '%s | Rollout %02d/10' % (
                task.title(), result['rollout_index'])
            reader = imageio.get_reader(result['video']['path'])
            try:
                for frame in reader:
                    image = Image.fromarray(frame)
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((0, 0, width - 1, 31), fill=(12, 16, 24))
                    draw.text((8, 4), label, font=font, fill=(255, 255, 255))
                    writer.append_data(np.asarray(image))
                    total_frames += 1
            finally:
                reader.close()
    require(total_frames == sum(item['video']['frames'] for item in results),
            'aggregate lost frames')
    return validate_video(path, total_frames, width=width, height=height)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['lift', 'transport'], required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    task = args.task
    cfg_path = ROOT / task / 'config/dsrl.yaml'
    model_path = ROOT / task / 'runs/dsrl/final_model.zip'
    if args.smoke:
        cfg_path = ROOT / task / 'preflight/interface_fixture/config.yaml'
        model_path = ROOT / task / 'preflight/interface_fixture/checks/save_restore_model.zip'
    output_name = os.environ.get('VIDEO_OUTPUT_NAME', task)
    output = ROOT / ('preflight/video' if args.smoke else 'videos') / output_name
    if args.smoke:
        output = output / 'display_check'
    output.mkdir(parents=True, exist_ok=True)
    done = output / 'COMPLETED.json'
    cfg = OmegaConf.load(cfg_path)
    OmegaConf.resolve(cfg)
    validate_contract(cfg)
    require(int(cfg.env.max_episode_steps) == (300 if task == 'lift' else 800),
            'unexpected formal episode length')
    require(Path(imageio_ffmpeg.get_ffmpeg_exe()).is_file(), 'missing FFmpeg')
    model_hash = file_sha256(model_path)
    if not args.smoke:
        model_hash = verify_completed(task, cfg, model_path)
    if done.exists():
        previous = json.loads(done.read_text())
        require(previous['model_sha256'] == model_hash, 'completed video model mismatch')
        require(previous['display_cameras'] == VIDEO_CAMERAS[task],
                'completed video display layout mismatch')
        validate_video(Path(previous['combined']['path']), previous['combined']['frames'],
                       width=previous['combined']['width'],
                       height=previous['combined']['height'])
        require(file_sha256(previous['combined']['path']) == previous['combined']['sha256'],
                'completed combined video hash mismatch')
        print('VIDEO_ALREADY_COMPLETE ' + str(done), flush=True)
        return
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    env = make_visual_robomimic_env(cfg)
    try:
        policy = load_encoded_visual_policy(cfg)
        model = DSRL.load(str(model_path), device=str(cfg.device),
                          diffusion_act_dim=(int(cfg.act_steps), int(cfg.action_dim)))
        model.diffusion_policy = policy
        model.policy.set_training_mode(False)
        require(model.num_timesteps == (1 if args.smoke else 125000),
                'wrong DSRL checkpoint step')
        require(tuple(model.observation_space.shape) == (int(cfg.encoded_dim),),
                'wrong actor feature dimensions')
        results = []
        for index in range(1 if args.smoke else 10):
            results.append(render_one(task, cfg, model, policy, env, output,
                                      index, args.smoke, model_hash))
            atomic_json(output / 'STATUS.json', {'state': 'recording', 'task': task,
                        'rollouts_completed': len(results),
                        'target_rollouts': 1 if args.smoke else 10,
                        'updated_unix': time.time()})
    finally:
        raw = env.env.env
        close = getattr(raw, 'close', None) or getattr(raw.env, 'close', None)
        if close is not None:
            close()
    if args.smoke:
        repeated = [dict(results[0], rollout_index=i + 1) for i in range(10)]
        concat = combine(task, repeated, output / 'concatenation_fixture.mp4')
        atomic_json(output / 'SMOKE_PASSED.json', {'state': 'passed', 'task': task,
                    'smoke_only': True, 'rollout': results[0],
                    'concatenation_fixture': concat,
                    'fixture_scope': 'codec_test_repeats_one_action_chunk_ten_times',
                    'finished_unix': time.time()})
        print('VIDEO_SMOKE_PASSED ' + task, flush=True)
        return
    del model, policy
    gc.collect()
    torch.cuda.empty_cache()
    combined_path = output / (task + '_visual_dsrl_10rollouts.mp4')
    combined = combine(task, results, combined_path)
    result = {'state': 'complete', 'task': task, 'num_rollouts': 10,
              'display_cameras': VIDEO_CAMERAS[task],
              'seeds': [42 + i for i in range(10)], 'no_success_selection': True,
              'successes': sum(item['success'] for item in results),
              'model_sha256': model_hash, 'combined': combined, 'rollouts': results,
              'scope': 'fresh_visualization_separate_from_formal_200_evaluation',
              'finished_unix': time.time()}
    atomic_json(done, result)
    atomic_json(output / 'STATUS.json', {'state': 'complete', 'rollouts_completed': 10,
                'target_rollouts': 10, 'updated_unix': time.time()})
    print('VIDEO_COMPLETE ' + json.dumps(combined), flush=True)


if __name__ == '__main__':
    main()

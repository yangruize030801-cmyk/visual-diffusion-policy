"""Render the recorded visual Transport actions from the presentation's panorama camera."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path('/home/yrz/lift_transport_visual')
sys.path.insert(0, str(ROOT / 'source'))
from run_pipeline import ENV

os.environ.update(ENV)
os.environ['PATH'] = '/home/yrz/Transport/work/envs/dsrl39/bin:' + os.environ['PATH']
sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'code/dppo'),
                str(ROOT / 'code/stable-baselines3')]

import imageio.v2 as imageio
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from train_visual_dsrl import atomic_json, file_sha256
from visual_dsrl_env import make_visual_robomimic_env
from render_10_rollouts import validate_video

SOURCE = ROOT / 'videos/transport_rerun_20261028'
OUTPUT = SOURCE / 'panorama'
CAMERA = 'agentview'
WIDTH, HEIGHT, FPS = 1024, 768, 20
CHECK_FRAMES = (0, 200, 400, 600, 800)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def status(state, **kwargs):
    atomic_json(OUTPUT / 'STATUS.json', dict(
        state=state, target_rollouts=10, updated_unix=time.time(), **kwargs))


def frame(raw):
    before = raw.env.sim.get_state().flatten().copy()
    rgb = np.asarray(raw.render(mode='rgb_array', height=HEIGHT,
                                width=WIDTH, camera_name=CAMERA))
    require(rgb.shape == (HEIGHT, WIDTH, 3) and rgb.dtype == np.uint8,
            'Unexpected panorama RGB frame')
    require(np.array_equal(before, raw.env.sim.get_state().flatten()),
            'Rendering changed the simulator state')
    return rgb


def compare_original_frame(raw, reader, index):
    reference = reader.get_data(index)
    actual = np.concatenate([
        np.asarray(raw.render(mode='rgb_array', height=512, width=512,
                              camera_name=camera))
        for camera in ('shouldercamera0', 'shouldercamera1')], axis=1)
    error = np.abs(reference.astype(np.float32) - actual.astype(np.float32))
    result = dict(frame=index, mean_absolute_error=float(error.mean()),
                  fraction_pixels_over_20=float((error > 20).mean()))
    require(result['mean_absolute_error'] < 3.0 and
            result['fraction_pixels_over_20'] < 0.025,
            'Replay differs from recorded trajectory: ' + json.dumps(result))
    return result


def reset_recorded(env, item, trace):
    seed = int(item['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.reset(seed=seed)
    raw = env.env.env
    initial = raw.env.sim.get_state().flatten().copy()
    require(np.array_equal(initial, trace['initial_state']),
            'Reset does not match the recorded initial simulator state')
    require(hashlib.sha256(initial.tobytes()).hexdigest() ==
            item['initial_state_sha256'], 'Initial state hash differs')
    return raw


def replay_one(env, cfg, item):
    index = int(item['rollout_index'])
    trace_path = Path(item['trace']['path'])
    require(file_sha256(trace_path) == item['trace']['sha256'], 'Trace hash differs')
    trace = np.load(trace_path)
    actions = trace['executed_normalized_actions']
    require(actions.shape == (800, 14) and np.isfinite(actions).all(),
            'Recorded actions are incomplete')
    raw = reset_recorded(env, item, trace)
    video = OUTPUT / ('rollout_%02d.mp4' % index)
    report_path = video.with_suffix('.json')
    if report_path.exists():
        old = json.loads(report_path.read_text())
        require(old['source_trace_sha256'] == item['trace']['sha256'] and
                old['camera'] == CAMERA, 'Existing replay provenance differs')
        require(file_sha256(video) == old['video']['sha256'], 'Replay hash differs')
        return old
    require(not video.exists(), 'Partial replay needs inspection: ' + str(video))
    writer = imageio.get_writer(video, fps=FPS, codec='libx264', quality=8,
                                macro_block_size=16)
    reader = imageio.get_reader(item['video']['path'])
    checks, rewards, success = [], [], False
    started = time.time()
    try:
        checks.append(compare_original_frame(raw, reader, 0))
        writer.append_data(frame(raw))
        for step, action in enumerate(actions, 1):
            _, reward, _, _ = env.env.step(action)
            rewards.append(float(reward) - float(cfg.env.reward_offset))
            success |= float(reward) > 0.0
            writer.append_data(frame(raw))
            if step in CHECK_FRAMES:
                checks.append(compare_original_frame(raw, reader, step))
            if step % 100 == 0:
                status('rendering', rollouts_completed=index - 1,
                       current_rollout=index, atomic_steps=step)
    finally:
        writer.close()
        reader.close()
    require(success == item['success'], 'Replay success differs from recorded rollout')
    require(abs(sum(rewards) - item['reward']) < 1e-6, 'Replay reward differs')
    result = dict(
        state='passed', rollout_index=index, seed=int(item['seed']),
        camera=CAMERA, source_trace_sha256=item['trace']['sha256'],
        source_model_sha256=item['model_sha256'],
        initial_state_sha256=item['initial_state_sha256'],
        atomic_steps=800, success=success, reward=sum(rewards),
        source_camera_checks=checks, elapsed_seconds=time.time()-started,
        policy_observation_unchanged=True,
        video=validate_video(video, 801, width=WIDTH, height=HEIGHT, fps=FPS))
    atomic_json(report_path, result)
    status('rendering', rollouts_completed=index, current_rollout=index, atomic_steps=800)
    print('PANORAMA_ROLLOUT_COMPLETE ' + json.dumps(result), flush=True)
    return result


def combine(items):
    path = OUTPUT / 'transport_visual_dsrl_10rollouts_panorama.mp4'
    playlist = OUTPUT / 'concat.txt'
    playlist.write_text(''.join("file '%s'\n" % i['video']['path'] for i in items))
    temporary = path.with_name(path.stem + '.partial.mp4')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0',
                    '-i', str(playlist), '-map', '0:v:0', '-c', 'copy',
                    '-movflags', '+faststart', str(temporary)], check=True)
    os.replace(temporary, path)
    return validate_video(path, 8010, width=WIDTH, height=HEIGHT, fps=FPS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    complete = json.loads((SOURCE / 'COMPLETED.json').read_text())
    require(complete['state'] == 'complete' and complete['num_rollouts'] == 10,
            'Source batch is incomplete')
    cfg = OmegaConf.load(ROOT / 'transport/config/dsrl.yaml')
    OmegaConf.resolve(cfg)
    require(list(cfg.env.image_keys) == ['shouldercamera0_image', 'shouldercamera1_image'],
            'Visual policy input changed')
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    env = make_visual_robomimic_env(cfg)
    try:
        if args.probe:
            item = complete['rollouts'][0]
            trace = np.load(item['trace']['path'])
            raw = reset_recorded(env, item, trace)
            preview = frame(raw)
            Image.fromarray(preview).save(OUTPUT / 'panorama_preview.png')
            ref = imageio.get_reader(item['video']['path'])
            try:
                comparison = compare_original_frame(raw, ref, 0)
            finally:
                ref.close()
            print('PROBE_PASSED ' + json.dumps(dict(camera=CAMERA, width=WIDTH,
                  height=HEIGHT, comparison=comparison,
                  camera_names=list(raw.env.sim.model.camera_names))), flush=True)
            return
        status('rendering', rollouts_completed=0)
        items = [replay_one(env, cfg, item) for item in complete['rollouts']]
    finally:
        raw = env.env.env
        close = getattr(raw, 'close', None) or getattr(raw.env, 'close', None)
        if close is not None:
            close()
    status('combining', rollouts_completed=10)
    combined = combine(items)
    result = dict(state='complete', task='transport', algorithm='visual_dp_plus_dsrl_na',
                  num_rollouts=10, camera=CAMERA, seeds=[i['seed'] for i in items],
                  successes=sum(i['success'] for i in items),
                  source_completed_sha256=file_sha256(SOURCE / 'COMPLETED.json'),
                  source_model_sha256=complete['model_sha256'],
                  recorded_actions_replayed=True, all_source_camera_checks_passed=True,
                  combined=combined, rollouts=items, finished_unix=time.time())
    atomic_json(OUTPUT / 'COMPLETED.json', result)
    status('complete', rollouts_completed=10)
    print('PANORAMA_COMPLETE ' + json.dumps(combined), flush=True)


if __name__ == '__main__':
    main()

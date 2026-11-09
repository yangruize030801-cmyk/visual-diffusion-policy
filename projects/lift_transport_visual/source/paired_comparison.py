"""Replay selected formal evaluation cases and build paired comparison videos."""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

ROOT = Path('/home/yrz/lift_transport_visual')
sys.path.insert(0, str(ROOT / 'source'))
from run_pipeline import ENV

os.environ.update(ENV)
os.environ['PATH'] = '/home/yrz/Transport/work/envs/dsrl39/bin:' + os.environ['PATH']
sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'code/dppo'),
                str(ROOT / 'code/stable-baselines3')]

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import DSRL
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from render_10_rollouts import VIDEO_CAMERAS, validate_video
from train_visual_dsrl import atomic_json, file_sha256, validate_contract
from visual_dsrl_env import EncodedVisualVecEnvWrapper, make_visual_robomimic_env
from visual_dsrl_policy import load_encoded_visual_policy

OUT = ROOT / 'comparisons'
CASES = {'lift': [35, 63], 'transport': [1, 4, 5, 9]}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def formal_results(task):
    folder = ROOT / task
    complete = json.loads((folder / 'COMPLETED.json').read_text())
    paired = json.loads((folder / 'eval/PAIRED_AUDIT.json').read_text())
    require(complete['state'] == 'complete' and paired['state'] == 'passed',
            'formal task or paired audit incomplete')
    results = {mode: json.loads((folder / ('eval/visual_' + mode + '_result.json')).read_text())
               for mode in ['dp', 'dsrl']}
    require(all(r['num_episodes'] == 200 and r['n_envs'] == 10 and
                r['episodes_per_worker'] == 20 for r in results.values()),
            'unexpected formal evaluation protocol')
    require(results['dp']['base_policy_sha256'] ==
            results['dsrl']['base_policy_sha256'] == complete['dp_checkpoint_sha256'],
            'formal base DP checkpoint mismatch')
    require(results['dsrl']['model_sha256'] == complete['dsrl_model_sha256'],
            'formal DSRL checkpoint mismatch')
    require(results['dp']['baseline_noise_seed'] == 12345 and
            results['dsrl']['deterministic_dsrl_actor'],
            'unexpected formal actor/noise protocol')
    by_key = {}
    for mode, result in results.items():
        by_key[mode] = {(e['env_index'], e['episode_index_within_worker']): e
                        for e in result['episodes']}
    require(by_key['dp'].keys() == by_key['dsrl'].keys(),
            'formal episode keys differ')
    for key in by_key['dp']:
        require(by_key['dp'][key]['initial_state_sha256'] ==
                by_key['dsrl'][key]['initial_state_sha256'],
                'formal initial states differ')
    return results, by_key


def selected_cases(task, results):
    output = {}
    for index in CASES[task]:
        dp = results['dp']['episodes'][index]
        dsrl = results['dsrl']['episodes'][index]
        key = (dp['env_index'], dp['episode_index_within_worker'])
        require(key == (dsrl['env_index'], dsrl['episode_index_within_worker']) and
                dp['initial_state_sha256'] == dsrl['initial_state_sha256'] and
                not dp['success'] and dsrl['success'],
                'selected case is not a paired DP failure and DSRL success')
        output[key] = index
    return output


class RecordedEnv(gym.Wrapper):
    def __init__(self, env, task, mode, env_index, targets, output):
        super().__init__(env)
        self.task, self.mode, self.env_index = task, mode, env_index
        self.targets, self.output = targets, output
        self.episode_index = -1
        self.writer = None
        self.frames = 0
        self.atomic_steps = 0
        self.success = False
        self.reward_total = 0.0
        self.image_env = env.env.env
        self.raw = self.image_env.env
        self.original_step = self.image_env.step
        self.image_env.step = self.record_atomic_step

    def capture(self):
        frames = []
        for camera in VIDEO_CAMERAS[self.task]:
            frame = np.asarray(self.raw.render(mode='rgb_array', height=512,
                                               width=512, camera_name=camera))
            require(frame.shape == (512, 512, 3) and frame.dtype == np.uint8,
                    'invalid rendered camera frame')
            frames.append(frame)
        self.writer.append_data(np.concatenate(frames, axis=1))
        self.frames += 1

    def record_atomic_step(self, action):
        result = self.original_step(action)
        if self.writer is not None:
            self.atomic_steps += 1
            self.capture()
        return result

    def reset(self, **kwargs):
        require(self.writer is None, 'previous video writer still open')
        observation, info = self.env.reset(**kwargs)
        self.episode_index += 1
        key = (self.env_index, self.episode_index)
        if key in self.targets:
            self.case_index = self.targets[key]
            self.path = self.output / ('case_%03d_%s.partial.mp4' %
                                       (self.case_index, self.mode))
            require(not self.path.exists(), 'partial video needs inspection: ' + str(self.path))
            require(not (self.output / ('case_%03d_%s.json' %
                                         (self.case_index, self.mode))).exists(),
                    'existing case recording needs inspection')
            self.writer = imageio.get_writer(self.path, fps=20, codec='libx264',
                                             quality=8, macro_block_size=16)
            initial = np.asarray(self.raw.env.sim.get_state().flatten(), dtype=np.float64)
            self.initial_hash = hashlib.sha256(initial.tobytes()).hexdigest()
            self.capture()
            require(np.array_equal(initial, self.raw.env.sim.get_state().flatten()),
                    'initial frame capture changed simulator state')
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if self.writer is not None:
            self.reward_total += float(reward)
            self.success |= bool(info.get('is_success', False))
            if terminated or truncated:
                self.writer.close()
                self.writer = None
                require(self.frames == self.atomic_steps + 1 and
                        self.atomic_steps == (300 if self.task == 'lift' else 800),
                        'recorded frame/action count differs from formal horizon')
                require(info['initial_state_sha256'] == self.initial_hash,
                        'recorded initial state hash changed')
                width = 512 * len(VIDEO_CAMERAS[self.task])
                video = validate_video(self.path, self.frames, width=width)
                final_path = self.path.with_name(self.path.name.replace('.partial.mp4', '.mp4'))
                self.path.rename(final_path)
                video['path'] = str(final_path)
                report = {'task': self.task, 'mode': self.mode,
                          'formal_global_index': self.case_index,
                          'env_index': self.env_index,
                          'episode_index_within_worker': self.episode_index,
                          'initial_state_sha256': self.initial_hash,
                          'success': self.success, 'episode_reward': self.reward_total,
                          'atomic_steps': self.atomic_steps,
                          'display_cameras': VIDEO_CAMERAS[self.task],
                          'video': video}
                atomic_json(self.output / ('case_%03d_%s.json' %
                                           (self.case_index, self.mode)), report)
        return observation, reward, terminated, truncated, info

    def close(self):
        self.image_env.step = self.original_step
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        self.env.close()


def make_recorded_env(cfg, seed, task, mode, index, targets, output):
    random.seed(seed)
    np.random.seed(seed)
    env = Monitor(make_visual_robomimic_env(cfg))
    return RecordedEnv(env, task, mode, index, targets, output)


def replay(task, mode):
    results, by_key = formal_results(task)
    selected = selected_cases(task, results)
    cfg = OmegaConf.load(ROOT / task / 'config/dsrl.yaml')
    OmegaConf.resolve(cfg)
    validate_contract(cfg)
    require(file_sha256(cfg.base_policy_path) == results[mode]['base_policy_sha256'],
            'current DP checkpoint hash changed')
    if mode == 'dsrl':
        require(file_sha256(results[mode]['model_path']) ==
                results[mode]['model_sha256'], 'current DSRL model hash changed')
    output = OUT / task
    output.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    raw = SubprocVecEnv([partial(make_recorded_env, cfg, 42 + i, task, mode, i,
                                 selected, output) for i in range(10)])
    env = None
    try:
        policy = load_encoded_visual_policy(cfg)
        env = EncodedVisualVecEnvWrapper(raw, policy, cfg.encoded_dim, cfg.act_steps,
                                         cfg.action_dim, cfg.train.action_magnitude,
                                         action_input_mode='physical')
        model = None
        if mode == 'dsrl':
            model = DSRL.load(str(results[mode]['model_path']), env=env,
                              device=str(cfg.device),
                              diffusion_act_dim=(int(cfg.act_steps), int(cfg.action_dim)))
            model.diffusion_policy = policy
            model.policy.set_training_mode(False)
        env.seed(42)
        observation = env.reset()
        counts = np.zeros(10, dtype=np.int64)
        successes = np.zeros(10, dtype=bool)
        reward_sum = np.zeros(10)
        found = set()
        checked = 0
        generator = torch.Generator(device=policy.device)
        generator.manual_seed(12345)
        max_chunks = (max(key[1] for key in selected) + 1) * math.ceil(
            int(cfg.env.max_episode_steps) / int(cfg.act_steps)) + 10
        with torch.no_grad():
            for step in range(max_chunks):
                if mode == 'dp':
                    noise = torch.randn((10, int(cfg.act_steps), int(cfg.action_dim)),
                                        generator=generator, device=policy.device)
                else:
                    noise, _ = model.predict(observation, deterministic=True)
                    noise = np.asarray(noise).reshape(10, int(cfg.act_steps),
                                                      int(cfg.action_dim))
                physical = policy(observation, noise, return_numpy=True).reshape(10, -1)
                observation, reward, done, infos = env.step(physical)
                require(env.action_decode_count == 0 and
                        np.array_equal(env.last_forwarded_physical_actions, physical),
                        'physical action forwarding differs from formal evaluator')
                successes |= np.asarray([bool(i.get('is_success', False)) for i in infos])
                reward_sum += np.asarray(reward)
                for i in range(10):
                    if done[i]:
                        key = (i, int(counts[i]))
                        expected = by_key[mode][key]
                        require(infos[i]['initial_state_sha256'] ==
                                expected['initial_state_sha256'],
                                'initial state differs from formal evaluation: ' + str(key))
                        require(bool(successes[i]) == expected['success'] and
                                abs(reward_sum[i] - expected['episode_reward']) < 1e-5,
                                'outcome differs from formal evaluation: ' + str(key))
                        checked += 1
                        if key in selected:
                            found.add(key)
                            print('MATCHED_CASE', task, mode, selected[key],
                                  'success', bool(successes[i]), flush=True)
                        counts[i] += 1
                        successes[i] = False
                        reward_sum[i] = 0
                if step % 25 == 0:
                    atomic_json(output / (mode + '_STATUS.json'),
                                {'state': 'replaying', 'mode': mode, 'chunk_steps': step + 1,
                                 'formal_episodes_matched': checked,
                                 'selected_cases_matched': len(found),
                                 'selected_cases_target': len(selected),
                                 'updated_unix': time.time()})
                if found == selected.keys():
                    break
        require(found == selected.keys(), 'not all selected cases replayed')
        for key, index in selected.items():
            p = output / ('case_%03d_%s.json' % (index, mode))
            report = json.loads(p.read_text())
            expected = by_key[mode][key]
            require(report['initial_state_sha256'] == expected['initial_state_sha256'] and
                    report['success'] == expected['success'] and
                    abs(report['episode_reward'] - expected['episode_reward']) < 1e-5,
                    'recorded case report differs from formal result')
        atomic_json(output / (mode + '_REPLAY_PASSED.json'),
                    {'state': 'passed', 'task': task, 'mode': mode,
                     'formal_episodes_matched': checked,
                     'selected_global_indices': list(CASES[task]),
                     'finished_unix': time.time()})
        print('REPLAY_PASSED', task, mode, checked, flush=True)
    finally:
        if env is not None:
            env.close()
        else:
            raw.close()
        gc.collect()
        torch.cuda.empty_cache()


def make_pair(task, index, output):
    reports = {mode: json.loads((output / ('case_%03d_%s.json' %
                                           (index, mode))).read_text())
               for mode in ['dp', 'dsrl']}
    dp, dsrl = reports['dp'], reports['dsrl']
    require(dp['initial_state_sha256'] == dsrl['initial_state_sha256'] and
            not dp['success'] and dsrl['success'], 'paired case outcome mismatch')
    require(dp['atomic_steps'] == dsrl['atomic_steps'] and
            dp['video']['frames'] == dsrl['video']['frames'],
            'paired videos have different lengths')
    frames = dp['video']['frames']
    width = dp['video']['width']
    require(width == dsrl['video']['width'], 'paired camera layout differs')
    height = dp['video']['height'] * 2 if task == 'transport' else dp['video']['height']
    combined_width = width if task == 'transport' else width * 2
    path = output / ('case_%03d_dp_fail_dsrl_success.mp4' % index)
    require(not path.exists(), 'existing paired video requires inspection')
    font_path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    font = ImageFont.truetype(str(font_path), 19) if font_path.exists() else ImageFont.load_default()
    readers = {mode: imageio.get_reader(report['video']['path'])
               for mode, report in reports.items()}
    try:
        with imageio.get_writer(path, fps=20, codec='libx264', quality=8,
                                macro_block_size=16) as writer:
            for frame_index in range(frames):
                canvas = Image.new('RGB', (combined_width, height))
                for mode, reader in readers.items():
                    frame = Image.fromarray(reader.get_data(frame_index))
                    x = 0 if task == 'transport' or mode == 'dp' else width
                    y = 0 if task == 'lift' or mode == 'dp' else height // 2
                    canvas.paste(frame, (x, y))
                draw = ImageDraw.Draw(canvas)
                for mode in ['dp', 'dsrl']:
                    x = 0 if task == 'transport' or mode == 'dp' else width
                    y = 0 if task == 'lift' or mode == 'dp' else height // 2
                    label = ('DP | FAIL' if mode == 'dp' else 'DP+DSRL | SUCCESS')
                    draw.rectangle((x, y, x + width - 1, y + 32), fill=(12, 16, 24))
                    draw.text((x + 9, y + 4), label, font=font, fill=(255, 255, 255))
                writer.append_data(np.asarray(canvas))
    finally:
        for reader in readers.values():
            reader.close()
    video = validate_video(path, frames, width=combined_width, height=height)
    return {'formal_global_index': index, 'task': task,
            'env_index': dp['env_index'],
            'episode_index_within_worker': dp['episode_index_within_worker'],
            'initial_state_sha256': dp['initial_state_sha256'],
            'dp': dp, 'dsrl': dsrl, 'paired_video': video}


def assemble(task):
    output = OUT / task
    for mode in ['dp', 'dsrl']:
        require(json.loads((output / (mode + '_REPLAY_PASSED.json')).read_text())['state'] ==
                'passed', 'formal replay missing: ' + mode)
    cases = [make_pair(task, index, output) for index in CASES[task]]
    result = {'state': 'complete', 'task': task,
              'method_labels': ['visual_dp', 'visual_dp_plus_dsrl_na'],
              'selection': 'formal_200_DP_failure_and_DSRL_success',
              'selected_global_indices': list(CASES[task]),
              'cases': cases, 'finished_unix': time.time()}
    atomic_json(output / 'COMPLETED.json', result)
    print('COMPARISON_COMPLETE', task, len(cases), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['lift', 'transport'], required=True)
    parser.add_argument('--stage', choices=['dp', 'dsrl', 'assemble'], required=True)
    args = parser.parse_args()
    if args.stage == 'assemble':
        assemble(args.task)
    else:
        replay(args.task, args.stage)


if __name__ == '__main__':
    main()

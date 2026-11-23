"""Evaluate the Can distilled visual DP with the existing 200-episode protocol."""

import argparse
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/home/yrz/dual_rgb_dp_distill')
SHARED = Path('/home/yrz/visual_dsrl_na')
sys.path[:0] = [str(SHARED / 'eval_scripts'), str(SHARED / 'source'),
                str(SHARED / 'source/dppo'), str(SHARED / 'source/stable-baselines3')]

from omegaconf import OmegaConf
import torch
from visual_paired_eval_200 import (
    atomic_json, collect_eval, paired_initial_states, require, sha256_file,
)
from visual_dsrl_policy import load_encoded_visual_policy

CONFIG = SHARED / 'source/visual_dsrl_can_distilled_student.yaml'
REFERENCE = SHARED / 'eval/visual_dp_dsrl_200_physical_20261109/can'
EXPECTED_CHECKPOINT_SHA = '42e9f44bb6275c03fddb081ac54be70ed3eef6d1ef728c099cb8b32b69de2ee1'
EXPECTED_EVALUATOR_SHA = '0a3aefa91a36a30e38f55280cf09068e5240f9ae80d06c5d7404e9b07184acca'


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        'state': 'initializing', 'task': 'can',
        'experiment': 'distilled_visual_dp_without_dsrl',
        'started_at': now(), 'runner_path': str(Path(__file__).resolve()),
        'runner_sha256': sha256_file(__file__),
        'config_path': str(CONFIG), 'config_sha256': sha256_file(CONFIG),
        'n_envs': 10, 'num_episodes': 200, 'environment_seed': 42,
        'initial_noise': 'standard_gaussian', 'initial_noise_seed': 12345,
        'dsrl_model_path': None,
        'reference_result': str(REFERENCE / 'visual_dp_result.json'),
        'input_contract': 'dual_rgb_plus_9d_proprioception_no_object_state',
    }
    atomic_json(output / 'RUN_MANIFEST.json', manifest)
    try:
        cfg = OmegaConf.load(CONFIG)
        OmegaConf.resolve(cfg)
        reference_summary = json.loads((REFERENCE / 'paired_summary.json').read_text())
        reference = json.loads((REFERENCE / 'visual_dp_result.json').read_text())
        shared_evaluator = SHARED / 'eval_scripts/visual_paired_eval_200.py'
        require(sha256_file(shared_evaluator) == EXPECTED_EVALUATOR_SHA,
                'Shared evaluator hash changed')
        require(sha256_file(cfg.base_policy_path) == EXPECTED_CHECKPOINT_SHA,
                'Expected distilled student checkpoint was not selected')
        for filename, key in [('visual_dsrl_env.py', 'visual_env_sha256'),
                              ('visual_dsrl_policy.py', 'visual_policy_sha256')]:
            require(sha256_file(SHARED / 'source' / filename) == reference_summary[key],
                    f'Reference implementation changed: {filename}')
        reference_cfg = OmegaConf.to_container(
            OmegaConf.load(reference_summary['config_path']), resolve=False)
        student_cfg = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=False)
        for values in (reference_cfg, student_cfg):
            values.pop('base_policy_path')
            values.pop('base_policy_sha256')
        require(reference_cfg == student_cfg,
                'Evaluation configuration differs beyond the frozen checkpoint')
        require(reference['num_episodes'] == 200 and reference['n_envs'] == 10
                and reference['seed'] == 42, 'Reference protocol mismatch')
        manifest.update({
            'state': 'evaluating', 'base_policy_path': str(cfg.base_policy_path),
            'base_policy_sha256': EXPECTED_CHECKPOINT_SHA,
            'evaluator_path': str(shared_evaluator),
            'evaluator_sha256': EXPECTED_EVALUATOR_SHA,
            'reference_result_sha256': sha256_file(REFERENCE / 'visual_dp_result.json'),
            'reference_visual_dp': reference_summary['visual_dp'],
            'gpu': torch.cuda.get_device_name(0),
        })
        atomic_json(output / 'RUN_MANIFEST.json', manifest)
        policy = load_encoded_visual_policy(cfg)
        require(not any(p.requires_grad for p in policy.base_policy.parameters()),
                'Evaluation policy must be frozen')
        print('EVAL_STAGE=distilled_visual_dp_only; DSRL_MODEL=none', flush=True)
        result = collect_eval(cfg, policy, 'dp', None, 10, 200, 42)
        result['algorithm'] = 'distilled_visual_dp'
        atomic_json(output / 'distilled_visual_dp_result.json', result)
        reference_states = paired_initial_states(reference)
        student_states = paired_initial_states(result)
        require(len(student_states) == 200 and student_states == reference_states,
                'The 200 initial states do not match the original visual DP evaluation')
        original = {(e['env_index'], e['env_episode_index']): e['success']
                    for e in reference['episodes']}
        student = {(e['env_index'], e['env_episode_index']): e['success']
                   for e in result['episodes']}
        counts = {'both_success': 0, 'student_only_success': 0,
                  'original_only_success': 0, 'both_failure': 0}
        for key in original:
            label = ('both_success' if original[key] and student[key] else
                     'student_only_success' if student[key] else
                     'original_only_success' if original[key] else 'both_failure')
            counts[label] += 1
        summary = {
            **manifest, 'state': 'complete', 'finished_at': now(),
            'same_initial_states_verified': True,
            'one_decode_and_physical_forwarding_verified': True,
            'distilled_visual_dp': {k: result[k] for k in
                ('num_episodes', 'successes', 'success_rate', 'avg_episode_reward',
                 'elapsed_seconds')},
            'success_rate_delta_vs_original_visual_dp':
                result['success_rate'] - reference['success_rate'],
            'paired_outcomes': counts,
        }
        atomic_json(output / 'COMPLETED.json', summary)
        atomic_json(output / 'RUN_MANIFEST.json', summary)
        print(json.dumps(summary, indent=2), flush=True)
    except Exception:
        manifest.update({'state': 'failed', 'finished_at': now(),
                         'error': traceback.format_exc()})
        atomic_json(output / 'FAILED.json', manifest)
        atomic_json(output / 'RUN_MANIFEST.json', manifest)
        raise


if __name__ == '__main__':
    main()

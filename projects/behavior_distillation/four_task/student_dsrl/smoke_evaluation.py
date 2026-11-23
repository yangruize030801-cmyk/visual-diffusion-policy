"""Exercise the task's real evaluator with the serialized preflight actor."""

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf
from run_queue import ROOT, VISUAL, SPECS, atomic_json, digest, read_json, require, state_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=SPECS, required=True)
    args = parser.parse_args()
    task = args.task
    spec = SPECS[task]
    sys.path[:0] = [str(spec['source']), str(spec['source'] / 'dppo'),
                    str(spec['source'] / 'stable-baselines3')]
    cfg = OmegaConf.load(ROOT / task / 'config.yaml')
    OmegaConf.resolve(cfg)
    out = ROOT / 'preflight' / task / 'evaluation_smoke'
    out.mkdir(exist_ok=False)
    model = out.parent / 'save_restore_model.zip'
    require(model.is_file(), 'The serialized preflight actor is missing')
    if task == 'square':
        sys.path.insert(0, str(VISUAL / 'eval_scripts'))
        from visual_paired_eval_200 import collect_eval
        from visual_dsrl_policy import load_encoded_visual_policy
        policy = load_encoded_visual_policy(cfg)
        result = collect_eval(cfg, policy, 'dsrl', str(model), 1, 1, 42)
        require(result['one_decode_and_physical_forwarding_verified'], 'Action forwarding failed')
        atomic_json(out / 'visual_dsrl_result.json', result)
    else:
        from evaluate import evaluate
        from train_visual_dsrl import validate_contract
        validate_contract(cfg)
        result = evaluate(cfg, 'dsrl', out, model, 1, 1)
        require(result['action_contract']['wrapper_dp_decode_calls'] == 0, 'Extra DP decode')
        require(result['action_contract']['physical_action_forwarding_verified'], 'Action forwarding failed')
    baseline = read_json(ROOT / 'PLAN.json')['tasks'][task]['baseline_result']
    expected = state_map(read_json(baseline))
    observed = state_map(result)
    require(len(result['episodes']) == result['num_episodes'] == len(observed) == 1,
            'Smoke evaluation did not produce one complete episode')
    require(all(expected.get(key) == value for key,value in observed.items()),
            'Smoke evaluation initial state differs from the existing student baseline')
    atomic_json(out.parent / 'SMOKE_EVALUATION.json', {
        'state': 'passed', 'task': task, 'episodes': 1,
        'source': str(spec['source']), 'actor_checkpoint': str(model),
        'actor_sha256': digest(model), 'initial_state_matches_student_baseline': True,
        'one_decode_and_physical_forwarding_verified': True,
        'not_a_formal_success_rate': True})
    print('SAVED_ACTOR_EVALUATION_SMOKE_PASSED=' + task, flush=True)


if __name__ == '__main__':
    main()

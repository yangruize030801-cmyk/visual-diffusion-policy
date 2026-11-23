"""Train fresh DSRL-NA policies on the three audited visual students."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from omegaconf import OmegaConf


PARENT = Path('/home/yrz/dual_rgb_dp_distill_four_task')
ROOT = PARENT / 'student_dsrl'
PYTHON = Path('/home/yrz/Transport/work/envs/dsrl39/bin/python')
VISUAL = Path('/home/yrz/visual_dsrl_na')
LT = Path('/home/yrz/lift_transport_visual')
ORDER = ('square', 'transport', 'lift')
SPECS = {
    'square': {'source': VISUAL / 'source',
               'config': VISUAL / 'source/visual_dsrl_square_125k.yaml',
               'evaluator': VISUAL / 'eval_scripts/visual_paired_eval_200.py',
               'state_dim': 9, 'action_dim': 7, 'act_steps': 4},
    'transport': {'source': LT / 'source',
                  'config': LT / 'transport/config/dsrl.yaml',
                  'evaluator': LT / 'source/evaluate.py',
                  'state_dim': 18, 'action_dim': 14, 'act_steps': 8},
    'lift': {'source': LT / 'source',
             'config': LT / 'lift/config/dsrl.yaml',
             'evaluator': LT / 'source/evaluate.py',
             'state_dim': 9, 'action_dim': 7, 'act_steps': 4},
}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def state_map(result):
    return {(e['env_index'], e.get('env_episode_index', e.get('episode_index_within_worker'))):
            e['initial_state_sha256'] for e in result['episodes']}


def success_map(result):
    return {(e['env_index'], e.get('env_episode_index', e.get('episode_index_within_worker'))):
            bool(e['success']) for e in result['episodes']}


def environment(task):
    source = SPECS[task]['source']
    env = dict(os.environ)
    env.update({'PYTHONUNBUFFERED': '1', 'CUDA_VISIBLE_DEVICES': '0',
                'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl',
                'MPLBACKEND': 'Agg', 'WANDB_MODE': 'disabled',
                'D4RL_SUPPRESS_IMPORT_ERROR': '1',
                'MUJOCO_PY_MUJOCO_PATH': '/home/yrz/.mujoco/mujoco210',
                'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'})
    import_paths = [source, source / 'dppo', source / 'stable-baselines3']
    if task != 'square':
        import_paths.append(LT / 'code')
    env['PYTHONPATH'] = ':'.join(str(p) for p in import_paths)
    env['PATH'] = '/usr/lib/wsl/lib:' + env.get('PATH', '/usr/local/bin:/usr/bin:/bin')
    env['LD_LIBRARY_PATH'] = ':'.join(filter(None, (
        '/home/yrz/.mujoco/mujoco210/bin', '/usr/lib/wsl/lib',
        '/usr/lib/nvidia', env.get('LD_LIBRARY_PATH', ''))))
    return env


def resource_gate():
    available = subprocess.check_output(
        ['/usr/lib/wsl/lib/nvidia-smi', '--query-gpu=memory.free',
         '--format=csv,noheader,nounits'], text=True)
    free_mib = int(available.strip().splitlines()[0])
    apps = subprocess.check_output(
        ['/usr/lib/wsl/lib/nvidia-smi', '--query-compute-apps=pid',
         '--format=csv,noheader'], text=True)
    require(not any(line.strip().isdigit() for line in apps.splitlines()),
            'Another GPU process is active; refusing concurrent training')
    require(free_mib >= 6500, f'Insufficient free GPU memory: {free_mib} MiB')
    require(shutil.disk_usage(ROOT).free >= 40 * 1024**3,
            'Less than 40 GiB free disk space')
    return {'gpu_free_mib': free_mib, 'disk_free_gib': shutil.disk_usage(ROOT).free / 1024**3}


def status(task, stage, **fields):
    data = {'task': task, 'stage': stage, 'order': list(ORDER),
            'experiment': 'distilled_visual_dp_plus_fresh_dsrl_na',
            'updated_at': now(), **fields}
    atomic_json(ROOT / 'QUEUE_STATUS.json', data)
    if task:
        atomic_json(ROOT / task / 'STATUS.json', data)


def source_paths(task):
    spec = SPECS[task]
    names = ('train_visual_dsrl_125k.py', 'train_visual_dsrl.py',
             'visual_dsrl_policy.py', 'visual_dsrl_env.py', 'visual_dsrl_model.py')
    paths = [spec['source'] / name for name in names]
    paths.extend([spec['evaluator'], spec['config'], ROOT / 'code/preflight_visual_dsrl_125k.py',
                  ROOT / 'run_queue.py', ROOT / 'smoke_evaluation.py'])
    paths.extend((spec['source'] / 'stable-baselines3/stable_baselines3').rglob('dsrl.py'))
    return sorted(set(paths))


def verify_inputs(task, plan):
    item = plan['tasks'][task]
    require(digest(item['student_checkpoint']) == item['student_sha256'],
            f'{task}: student checkpoint changed')
    require(digest(item['baseline_result']) == item['baseline_result_sha256'],
            f'{task}: baseline record changed')
    require(digest(item['config']) == item['config_sha256'], f'{task}: config changed')
    for name, expected in item['source_sha256'].items():
        require(digest(name) == expected, f'{task}: source changed: {name}')


def prepare():
    require(not (ROOT / 'PLAN.json').exists(), 'A prepared plan already exists')
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'code').mkdir(exist_ok=True)
    shutil.copy2(LT / 'source/preflight_visual_dsrl_125k.py',
                 ROOT / 'code/preflight_visual_dsrl_125k.py')
    old_index = read_json(PARENT / 'RESULTS_INDEX.json')
    plan = {'state': 'prepared', 'prepared_at': now(), 'order': list(ORDER),
            'algorithm': 'dsrl_na', 'training_steps_per_task': 125000,
            'train_seed': 1, 'evaluation_seed': 42, 'evaluation_episodes_per_method': 200,
            'fresh_actor_critics_and_replay': True, 'frozen_visual_encoder_and_denoiser': True,
            'observation': 'dual RGB plus robot proprioception; no object state',
            'tasks': {}}
    for task in ORDER:
        spec = SPECS[task]
        model = old_index[task]['model']
        checkpoint = Path(model['path'])
        baseline_path = Path(old_index[task]['evaluation']['path'])
        baseline = read_json(baseline_path)
        require(baseline.get('state') == 'complete' and baseline['num_episodes'] == 200,
                f'{task}: incomplete student baseline')
        require(len(baseline['episodes']) == len(state_map(baseline)) == 200,
                f'{task}: missing baseline episodes')
        require(baseline.get('same_initial_states_verified') is True,
                f'{task}: baseline initial-state audit missing')
        require(digest(checkpoint) == model['sha256'] == baseline['student_checkpoint_sha256'],
                f'{task}: checkpoint and evaluated student differ')
        cfg = OmegaConf.load(spec['config'])
        previous = OmegaConf.to_container(cfg, resolve=True)
        cfg.base_policy_path = str(checkpoint)
        cfg.base_policy_sha256 = model['sha256']
        OmegaConf.resolve(cfg)
        current = OmegaConf.to_container(cfg, resolve=True)
        allowed = {'base_policy_path', 'base_policy_sha256', 'model'}
        require(all(previous[k] == current[k] for k in previous if k not in allowed),
                f'{task}: unintended configuration change')
        old_model, new_model = dict(previous['model']), dict(current['model'])
        old_model.pop('network_path'); new_model.pop('network_path')
        require(old_model == new_model, f'{task}: diffusion configuration changed')
        require(current['model']['network_path'] == str(checkpoint), 'Wrong network checkpoint')
        require((cfg.obs_dim, cfg.act_steps, cfg.action_dim) ==
                (spec['state_dim'], spec['act_steps'], spec['action_dim']), 'Wrong task dimensions')
        (ROOT / task).mkdir(exist_ok=True)
        config_path = ROOT / task / 'config.yaml'
        require(not config_path.exists(), f'Config already exists: {config_path}')
        OmegaConf.save(cfg, config_path)
        plan['tasks'][task] = {
            'student_checkpoint': str(checkpoint), 'student_sha256': model['sha256'],
            'baseline_result': str(baseline_path), 'baseline_result_sha256': digest(baseline_path),
            'baseline_successes': baseline['successes'], 'baseline_success_rate': baseline['success_rate'],
            'config': str(config_path), 'config_sha256': digest(config_path),
            'source_sha256': {str(p): digest(p) for p in source_paths(task)},
            'train_dir': str(ROOT / task / 'train'),
            'evaluation_dir': str(ROOT / task / 'eval_200'),
            'action_chunk': [spec['act_steps'], spec['action_dim']],
            'raw_robot_state_dim': spec['state_dim'], 'encoded_observation_dim': int(cfg.encoded_dim)}
        atomic_json(ROOT / task / 'STATUS.json', {'task': task, 'stage': 'queued', 'updated_at': now()})
    atomic_json(ROOT / 'PLAN.json', plan)
    atomic_json(ROOT / 'RESULTS_INDEX.json', {
        'experiment': 'distilled_visual_dp_plus_fresh_dsrl_na',
        'can_completed_reference': old_index['can_student_dp_plus_dsrl'],
        'tasks': {task: {'state': 'queued', **plan['tasks'][task]} for task in ORDER},
        'updated_at': now()})
    status(None, 'prepared')
    print(json.dumps(plan, indent=2), flush=True)


def execute(task, stage, argv, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    require(not log_path.exists(), f'Refusing to overwrite log: {log_path}')
    with log_path.open('w') as log:
        log.write(json.dumps({'argv': [str(x) for x in argv], 'started_at': now()}) + '\n')
        log.flush()
        with subprocess.Popen([str(x) for x in argv], cwd=SPECS[task]['source'],
                              env=environment(task), stdout=log, stderr=subprocess.STDOUT) as process:
            while True:
                progress = None
                train_status = ROOT / task / 'train/STATUS.json'
                if stage == 'training' and train_status.exists():
                    progress = read_json(train_status)
                status(task, stage, child_pid=process.pid, log=str(log_path), progress=progress)
                try:
                    code = process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    pass
    require(code == 0, f'{task}: {stage} exited with {code}; see {log_path}')


def preflight(plan):
    for task in ORDER:
        resource_gate()
        verify_inputs(task, plan)
        item = plan['tasks'][task]
        output = ROOT / 'preflight' / task
        report_path = output / 'preflight_report.json'
        passed = report_path.is_file() and read_json(report_path).get('state') == 'passed'
        if not passed:
            log_path = output / 'preflight.log'
            if log_path.exists():
                log_path = output / 'preflight_retry.log'
            execute(task, 'preflight', [PYTHON, ROOT / 'code/preflight_visual_dsrl_125k.py',
                    '--config', item['config'], '--output-dir', output], log_path)
        report = read_json(output / 'preflight_report.json')
        require(report['state'] == 'passed', f'{task}: preflight did not pass')
        require(all(g.get('passed', True) for g in report['gates'].values()),
                f'{task}: failed preflight gate')
        require(report['gates']['save_restore_and_evaluation_route']['passed'],
                f'{task}: save/restore check missing')
        smoke_path = output / 'SMOKE_EVALUATION.json'
        if not smoke_path.is_file() or read_json(smoke_path).get('state') != 'passed':
            execute(task, 'smoke_evaluation', [PYTHON, ROOT / 'smoke_evaluation.py', '--task', task],
                    output / 'smoke_evaluation.log')
        require(read_json(output / 'SMOKE_EVALUATION.json')['state'] == 'passed',
                f'{task}: evaluation smoke failed')
        atomic_json(ROOT / task / 'STATUS.json', {'task': task, 'stage': 'queued_preflight_passed',
                                                'updated_at': now()})
        print(f'PREFLIGHT_AND_EVALUATION_SMOKE_PASSED={task}', flush=True)
    atomic_json(ROOT / 'ALL_PREFLIGHTS_PASSED.json', {'state': 'passed', 'tasks': list(ORDER),
                                                   'finished_at': now()})


def audit_evaluation(task, item):
    out = Path(item['evaluation_dir'])
    dp = read_json(out / 'visual_dp_result.json')
    dsrl = read_json(out / 'visual_dsrl_result.json')
    previous = read_json(item['baseline_result'])
    for label, result in (('dp', dp), ('dsrl', dsrl)):
        require(result.get('state') == 'complete' and result['num_episodes'] == 200,
                f'{task} {label}: evaluation incomplete')
        require(len(result['episodes']) == len(state_map(result)) == 200,
                f'{task} {label}: duplicate or missing episodes')
        require(state_map(result) == state_map(previous), f'{task} {label}: initial states changed')
        require(sum(bool(e['success']) for e in result['episodes']) == result['successes'],
                f'{task} {label}: success count mismatch')
        if task == 'square':
            require(result['one_decode_and_physical_forwarding_verified'] and
                    result['wrapper_decode_batches'] == 0, f'{task}: action audit failed')
        else:
            audit = result['action_contract']
            require(audit['caller_dp_decodes_per_chunk'] == 1 and audit['wrapper_dp_decode_calls'] == 0
                    and audit['physical_action_forwarding_verified'], f'{task}: action audit failed')
            require(result['base_policy_sha256'] == item['student_sha256'],
                    f'{task}: evaluation used another DP')
    require(success_map(dp) == success_map(previous), f'{task}: baseline outcomes did not reproduce')
    model_path = Path(item['train_dir']) / 'final_model.zip'
    model_hash = digest(model_path)
    if task == 'square':
        paired = read_json(out / 'COMPLETED.json')
        require(paired['model_sha256'] == model_hash and
                paired['base_policy_sha256'] == item['student_sha256'], f'{task}: model hashes differ')
    else:
        require(dsrl['model_sha256'] == model_hash, f'{task}: DSRL checkpoint differs')
        require(read_json(out / 'PAIRED_AUDIT.json')['state'] == 'passed', f'{task}: pairing failed')
    summary = {'state': 'complete', 'task': task,
               'experiment': 'distilled_visual_dp_plus_fresh_dsrl_na',
               'student_checkpoint': item['student_checkpoint'], 'student_sha256': item['student_sha256'],
               'dsrl_checkpoint': str(model_path), 'dsrl_sha256': model_hash,
               'student_visual_dp': {k: dp[k] for k in ('num_episodes','successes','success_rate')},
               'student_visual_dp_plus_dsrl': {k: dsrl[k] for k in ('num_episodes','successes','success_rate')},
               'success_rate_delta': dsrl['success_rate'] - dp['success_rate'],
               'same_200_initial_states_as_student_baseline': True,
               'baseline_outcomes_reproduced': True, 'one_decode_and_physical_forwarding_verified': True,
               'finished_at': now()}
    atomic_json(ROOT / task / 'COMPLETED.json', summary)
    index = read_json(ROOT / 'RESULTS_INDEX.json')
    index['tasks'][task].update(summary)
    index['updated_at'] = now()
    atomic_json(ROOT / 'RESULTS_INDEX.json', index)
    return summary


def run():
    plan = read_json(ROOT / 'PLAN.json')
    require(not (ROOT / 'COMPLETED.json').exists(), 'This queue is already complete')
    with (ROOT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight(plan)
        for task in ORDER:
            verify_inputs(task, plan)
            resource_gate()
            item = plan['tasks'][task]
            train_dir = Path(item['train_dir'])
            require(not train_dir.exists(), f'{task}: training directory already exists')
            execute(task, 'training', [PYTHON, SPECS[task]['source'] / 'train_visual_dsrl_125k.py',
                    '--config', item['config'], '--run-dir', train_dir], ROOT / task / 'train.log')
            complete = read_json(train_dir / 'COMPLETED.json')
            manifest = read_json(train_dir / 'RUN_MANIFEST.json')
            require(complete['state'] == 'complete' and complete['sb3_timesteps'] == 125000,
                    f'{task}: formal training incomplete')
            require(manifest['base_policy_sha256'] == item['student_sha256'] and
                    manifest['algorithm'] == 'dsrl_na' and manifest['prior_2k_reused'] is False,
                    f'{task}: wrong training lineage')
            verify_inputs(task, plan)
            model = train_dir / 'final_model.zip'
            require(model.is_file() and model.stat().st_size > 1000000, f'{task}: missing final model')
            out = Path(item['evaluation_dir'])
            require(not out.exists(), f'{task}: evaluation directory already exists')
            out.mkdir()
            if task == 'square':
                execute(task, 'evaluating_200_rollouts', [PYTHON, SPECS[task]['evaluator'],
                        '--task', task, '--config', item['config'], '--model', model,
                        '--output-dir', out, '--n-envs', '10', '--n-episodes', '200', '--seed', '42'],
                        ROOT / task / 'evaluate.log')
            else:
                for mode in ('dp', 'dsrl'):
                    argv = [PYTHON, SPECS[task]['evaluator'], '--config', item['config'],
                            '--mode', mode, '--output-dir', out, '--n-envs', '10',
                            '--episodes-per-worker', '20']
                    if mode == 'dsrl':
                        argv += ['--model', model]
                    execute(task, f'evaluating_{mode}_200_rollouts', argv,
                            ROOT / task / f'evaluate_{mode}.log')
            summary = audit_evaluation(task, item)
            status(task, 'complete', result=summary)
            print(json.dumps(summary), flush=True)
        atomic_json(ROOT / 'COMPLETED.json', {'state': 'complete', 'finished_at': now(),
                                             'tasks': list(ORDER)})
        status(None, 'complete')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    try:
        run()
    except Exception as exc:
        current = read_json(ROOT / 'QUEUE_STATUS.json') if (ROOT / 'QUEUE_STATUS.json').exists() else {}
        failed = {**current, 'stage': 'failed', 'failed_stage': current.get('stage'),
                  'error': str(exc), 'traceback': traceback.format_exc(), 'updated_at': now()}
        atomic_json(ROOT / 'QUEUE_STATUS.json', failed)
        if current.get('task'):
            atomic_json(ROOT / current['task'] / 'STATUS.json', failed)
        raise


if __name__ == '__main__':
    main()

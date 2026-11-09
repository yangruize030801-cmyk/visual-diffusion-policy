"""Run paired formal-case replays and keep the Windows host awake."""
import ast
import base64
import fcntl
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path('/home/yrz/lift_transport_visual')
sys.path.insert(0, str(ROOT / 'source'))
from run_pipeline import ENV, PY

OUT = ROOT / 'comparisons'
CASES = {'lift': [35, 63], 'transport': [1, 4, 5, 9]}
SESSION = 'lift-transport-comparisons'


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def status(state, **extra):
    atomic_json(OUT / 'STATUS.json',
                {'state': state, 'updated_unix': time.time(), **extra})


def start_keepawake():
    tree = ast.parse((ROOT / 'source/start_keepawake.py').read_text())
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ['powershell', 'body']:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
    body = constants['body'].replace('keepawake.json', r'comparisons\keepawake.json')
    body = body.replace('lift-transport-visual', SESSION)
    if body == constants['body']:
        raise RuntimeError('Windows keep-awake helper was not adapted')
    encoded = base64.b64encode(body.encode('utf-16le')).decode()
    launch = ("$p = Start-Process powershell.exe -WindowStyle Hidden "
              "-ArgumentList @('-NoProfile','-NonInteractive','-EncodedCommand','"
              + encoded + "') -PassThru; Write-Output ('KEEP_AWAKE_PID=' + $p.Id)")
    subprocess.run([constants['powershell'], '-NoProfile', '-NonInteractive',
                    '-EncodedCommand', base64.b64encode(launch.encode('utf-16le')).decode()],
                   check=True)


def inventory(task):
    results = {}
    for mode in ['dp', 'dsrl']:
        path = ROOT / task / 'eval' / ('visual_' + mode + '_result.json')
        results[mode] = json.loads(path.read_text())
        if results[mode]['state'] != 'complete' or len(results[mode]['episodes']) != 200:
            raise RuntimeError('formal evaluation missing for ' + task + ' ' + mode)
    pairs = []
    by_mode = {}
    for mode, result in results.items():
        by_mode[mode] = {(e['env_index'], e['episode_index_within_worker']): e
                         for e in result['episodes']}
    if by_mode['dp'].keys() != by_mode['dsrl'].keys():
        raise RuntimeError('formal paired episode keys differ')
    counts = {'dp_fail_dsrl_success': 0, 'dp_success_dsrl_fail': 0,
              'both_success': 0, 'both_fail': 0}
    for index, dp in enumerate(results['dp']['episodes']):
        key = (dp['env_index'], dp['episode_index_within_worker'])
        dsrl = by_mode['dsrl'][key]
        if dp['initial_state_sha256'] != dsrl['initial_state_sha256']:
            raise RuntimeError('formal pair initial state differs')
        group = ('both_' + ('success' if dp['success'] else 'fail')
                 if dp['success'] == dsrl['success'] else
                 'dp_' + ('success_dsrl_fail' if dp['success']
                          else 'fail_dsrl_success'))
        counts[group] += 1
        pairs.append({'formal_global_index': index, 'env_index': key[0],
                      'episode_index_within_worker': key[1],
                      'initial_state_sha256': dp['initial_state_sha256'],
                      'dp_success': dp['success'], 'dsrl_success': dsrl['success'],
                      'dp_reward': dp['episode_reward'],
                      'dsrl_reward': dsrl['episode_reward'],
                      'classification': group})
    if sum(counts.values()) != 200:
        raise RuntimeError('formal inventory missing episodes')
    for index in CASES[task]:
        if pairs[index]['classification'] != 'dp_fail_dsrl_success':
            raise RuntimeError('selected case is not an improvement')
    return {'task': task, 'formal_episodes': 200, 'counts': counts,
            'dp_successes': results['dp']['successes'],
            'dsrl_successes': results['dsrl']['successes'],
            'selected_global_indices': CASES[task], 'pairs': pairs}


def main():
    OUT.mkdir(exist_ok=True)
    lock = (OUT / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUT / 'COMPLETED.json').exists():
        raise RuntimeError('comparison batch already completed')
    inventories = {task: inventory(task) for task in CASES}
    atomic_json(OUT / 'FORMAL_PAIRED_OUTCOMES.json', inventories)
    source = {name: hashlib.sha256((ROOT / 'source' / name).read_bytes()).hexdigest()
              for name in ['paired_comparison.py', 'paired_queue.py']}
    atomic_json(OUT / 'PLAN.json',
                {'selected_global_indices': CASES, 'source_sha256': source,
                 'formal_evaluation_protocol': '10 workers x 20 episodes',
                 'created_unix': time.time()})
    start_keepawake()
    for task in ['transport', 'lift']:
        for stage in ['dp', 'dsrl', 'assemble']:
            log = OUT / (task + '_' + stage + '.log')
            with log.open('ab', buffering=0) as handle:
                command = [PY, '-u', str(ROOT / 'source/paired_comparison.py'),
                           '--task', task, '--stage', stage]
                child = subprocess.Popen(command, env=ENV, cwd=ROOT / 'source',
                                         stdin=subprocess.DEVNULL,
                                         stdout=handle, stderr=handle)
                status('running', task=task, stage=stage, child_pid=child.pid,
                       log=str(log))
                if child.wait():
                    raise RuntimeError('comparison failed: ' + str(log))
    completed = {}
    for task in CASES:
        result = json.loads((OUT / task / 'COMPLETED.json').read_text())
        if result['state'] != 'complete' or len(result['cases']) != len(CASES[task]):
            raise RuntimeError('comparison case count mismatch: ' + task)
        completed[task] = {'case_count': len(result['cases']),
                           'paired_videos': [item['paired_video']['path']
                                             for item in result['cases']],
                           'report': str(OUT / task / 'COMPLETED.json')}
    atomic_json(OUT / 'COMPLETED.json',
                {'state': 'complete', 'tasks': completed,
                 'formal_outcomes': str(OUT / 'FORMAL_PAIRED_OUTCOMES.json'),
                 'finished_unix': time.time()})
    status('complete', tasks=completed)
    print('PAIRED_COMPARISONS_COMPLETE', json.dumps(completed), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        atomic_json(OUT / 'FAILED.json',
                    {'state': 'failed', 'error': str(error),
                     'traceback': traceback.format_exc(),
                     'failed_unix': time.time()})
        raise

"""Wait for formal training/evaluation, then produce both ten-rollout videos."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path('/home/yrz/lift_transport_visual')
sys.path.insert(0, str(ROOT / 'source'))
from run_pipeline import ENV, PY


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def status(stage, **extra):
    atomic_json(ROOT / 'videos/STATUS.json',
                {'state': stage, 'updated_unix': time.time(), **extra})


def main():
    directory = ROOT / 'videos'
    directory.mkdir(exist_ok=True)
    lock = (directory / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for task in ['lift', 'transport']:
        smoke = read(ROOT / 'preflight/video' / task / 'display_check/SMOKE_PASSED.json')
        if not smoke or smoke['state'] != 'passed':
            raise RuntimeError('video smoke has not passed: ' + task)
    hashes = {name: hashlib.sha256((ROOT / 'source' / name).read_bytes()).hexdigest()
              for name in ['render_10_rollouts.py', 'video_queue.py']}
    atomic_json(directory / 'PLAN.json', {
        'tasks': ['lift', 'transport'], 'rollouts_per_task': 10,
        'seeds': list(range(42, 52)), 'algorithm': 'final_visual_dp_plus_dsrl_na',
        'trigger': 'root COMPLETED.json plus task completion and formal paired audits',
        'source_sha256': hashes, 'created_unix': time.time()})
    while True:
        completed = read(ROOT / 'COMPLETED.json')
        if completed and completed.get('state') == 'complete':
            break
        queue = read(ROOT / 'QUEUE_STATUS.json')
        if queue and queue.get('state') == 'failed':
            status('blocked_by_training_failure', training_queue=queue)
        else:
            status('waiting_for_formal_completion', training_queue=queue)
        time.sleep(30)
    # Start-Process in the existing helper creates a hidden Windows process.
    # This helper watches the main training session; extend it to this video session.
    import ast
    constants = {}
    tree = ast.parse((ROOT / 'source/start_keepawake.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ['powershell', 'body']:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
    body = constants['body'].replace('keepawake.json', r'videos\keepawake.json')
    body = body.replace('lift-transport-visual 2>$null', 'lift-transport-videos 2>$null')
    import base64
    encoded = base64.b64encode(body.encode('utf-16le')).decode()
    command = "$p = Start-Process powershell.exe -WindowStyle Hidden -ArgumentList @('-NoProfile','-NonInteractive','-EncodedCommand','" + encoded + "') -PassThru; Write-Output ('VIDEO_KEEP_AWAKE_PID=' + $p.Id)"
    subprocess.run([constants['powershell'], '-NoProfile', '-NonInteractive',
                    '-EncodedCommand', base64.b64encode(command.encode('utf-16le')).decode()],
                   check=True)
    for task in ['lift', 'transport']:
        log = directory / (task + '_render.log')
        with log.open('ab', buffering=0) as handle:
            child = subprocess.Popen([PY, '-u', str(ROOT / 'source/render_10_rollouts.py'),
                                      '--task', task], env=ENV, cwd=ROOT / 'source',
                                     stdin=subprocess.DEVNULL, stdout=handle, stderr=handle)
            status('recording', task=task, child_pid=child.pid, log=str(log))
            code = child.wait()
        if code:
            raise RuntimeError(task + ' recording failed; inspect ' + str(log))
    results = {task: read(directory / task / 'COMPLETED.json')
               for task in ['lift', 'transport']}
    for task, result in results.items():
        if not result or result['state'] != 'complete' or result['num_rollouts'] != 10:
            raise RuntimeError('incomplete ten-rollout video: ' + task)
    atomic_json(directory / 'COMPLETED.json',
                {'state': 'complete', 'tasks': results, 'finished_unix': time.time()})
    status('complete', videos={task: result['combined']['path']
                              for task, result in results.items()})


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        failure = {'state': 'failed', 'error': str(error),
                   'traceback': traceback.format_exc(), 'failed_unix': time.time()}
        atomic_json(ROOT / 'videos/FAILED.json', failure)
        raise

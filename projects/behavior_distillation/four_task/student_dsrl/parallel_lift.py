"""Run Lift alongside Transport without allowing the serial queue to relaunch it."""

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback

import run_queue as queue


ROOT = queue.ROOT
TASK = "lift"
PYTHON = queue.PYTHON
SERIAL_QUEUE_FRAGMENT = "/student_dsrl/run_queue.py"


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def serial_queue_pids():
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except (FileNotFoundError, PermissionError, ProcessLookupError, UnicodeDecodeError):
            continue
        executable = Path(command.split()[0]).name if command.split() else ""
        if executable.startswith("python") and SERIAL_QUEUE_FRAGMENT in command:
            pids.append(int(entry.name))
    return sorted(pids)


def status(stage, **fields):
    data = {
        "task": TASK,
        "stage": stage,
        "execution": "parallel_with_transport",
        "updated_at": now(),
        **fields,
    }
    atomic_json(ROOT / TASK / "PARALLEL_STATUS.json", data)
    atomic_json(ROOT / TASK / "STATUS.json", data)


def transport_evaluating():
    path = ROOT / "QUEUE_STATUS.json"
    if not path.is_file():
        return False
    current = read_json(path)
    return (
        current.get("task") == "transport"
        and str(current.get("stage", "")).startswith("evaluating_")
    )


def execute_training(argv, log_path):
    log_path = Path(log_path)
    require(not log_path.exists(), f"Refusing to overwrite log: {log_path}")
    paused = False
    with log_path.open("w") as log:
        log.write(json.dumps({"argv": [str(x) for x in argv], "started_at": now()}) + "\n")
        log.flush()
        process = subprocess.Popen(
            [str(x) for x in argv],
            cwd=queue.SPECS[TASK]["source"],
            env=queue.environment(TASK),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            while True:
                should_pause = transport_evaluating()
                if should_pause and not paused:
                    os.kill(process.pid, signal.SIGSTOP)
                    paused = True
                elif paused and not should_pause:
                    os.kill(process.pid, signal.SIGCONT)
                    paused = False

                progress_path = ROOT / TASK / "train/STATUS.json"
                progress = read_json(progress_path) if progress_path.is_file() else None
                status(
                    "training_paused_for_transport_evaluation" if paused else "training",
                    child_pid=process.pid,
                    log=str(log_path),
                    progress=progress,
                    serial_queue_pids=serial_queue_pids(),
                )
                code = process.poll()
                if code is not None:
                    break
                time.sleep(15)
        finally:
            if paused and process.poll() is None:
                os.kill(process.pid, signal.SIGCONT)
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        require(code == 0, f"Lift training exited with {code}; see {log_path}")


def execute_evaluation(mode, item):
    out = Path(item["evaluation_dir"])
    argv = [
        PYTHON,
        queue.SPECS[TASK]["evaluator"],
        "--config",
        item["config"],
        "--mode",
        mode,
        "--output-dir",
        out,
        "--n-envs",
        "10",
        "--episodes-per-worker",
        "20",
    ]
    if mode == "dsrl":
        argv += ["--model", Path(item["train_dir"]) / "final_model.zip"]
    log_path = ROOT / TASK / f"evaluate_{mode}.log"
    require(not log_path.exists(), f"Refusing to overwrite log: {log_path}")
    with log_path.open("w") as log:
        log.write(json.dumps({"argv": [str(x) for x in argv], "started_at": now()}) + "\n")
        log.flush()
        process = subprocess.Popen(
            [str(x) for x in argv],
            cwd=queue.SPECS[TASK]["source"],
            env=queue.environment(TASK),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        while True:
            status(
                f"evaluating_{mode}_200_rollouts",
                child_pid=process.pid,
                log=str(log_path),
                serial_queue_pids=serial_queue_pids(),
            )
            try:
                code = process.wait(timeout=15)
                break
            except subprocess.TimeoutExpired:
                pass
    require(code == 0, f"Lift {mode} evaluation exited with {code}; see {log_path}")


def wait_for_transport_handoff():
    while True:
        transport_complete = ROOT / "transport/COMPLETED.json"
        pids = serial_queue_pids()
        status(
            "waiting_for_transport_handoff",
            transport_complete=transport_complete.is_file(),
            serial_queue_pids=pids,
        )
        if transport_complete.is_file() and not pids:
            return
        time.sleep(15)


def finalize_root(lift_summary):
    transport_summary = read_json(ROOT / "transport/COMPLETED.json")
    square_summary = read_json(ROOT / "square/COMPLETED.json")
    index = read_json(ROOT / "RESULTS_INDEX.json")
    for task in ("square", "transport", "lift"):
        require(index["tasks"][task].get("state") == "complete", f"{task}: index incomplete")

    for task, result in (
        ("square", square_summary),
        ("transport", transport_summary),
        ("lift", lift_summary),
    ):
        atomic_json(
            ROOT / task / "STATUS.json",
            {
                "task": task,
                "stage": "complete",
                "experiment": "distilled_visual_dp_plus_fresh_dsrl_na",
                "updated_at": now(),
                "result": result,
            },
        )

    handoff = {
        "state": "complete",
        "reason": "Lift was intentionally run in parallel with Transport",
        "duplicate_lift_launch_prevented": True,
        "transport": transport_summary,
        "lift": lift_summary,
        "finished_at": now(),
    }
    atomic_json(ROOT / "PARALLEL_HANDOFF_COMPLETED.json", handoff)
    atomic_json(
        ROOT / "COMPLETED.json",
        {
            "state": "complete",
            "finished_at": now(),
            "tasks": ["square", "transport", "lift"],
            "parallel_lift": True,
            "duplicate_lift_launch_prevented": True,
        },
    )
    atomic_json(
        ROOT / "QUEUE_STATUS.json",
        {
            "task": "all",
            "stage": "complete",
            "experiment": "distilled_visual_dp_plus_fresh_dsrl_na",
            "updated_at": now(),
            "parallel_lift": True,
            "duplicate_lift_launch_prevented": True,
        },
    )


def run():
    plan = read_json(ROOT / "PLAN.json")
    item = plan["tasks"][TASK]
    lock_path = ROOT / TASK / "parallel.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue.verify_inputs(TASK, plan)
        preflight = read_json(ROOT / "preflight/lift/preflight_report.json")
        smoke = read_json(ROOT / "preflight/lift/SMOKE_EVALUATION.json")
        require(preflight.get("state") == "passed", "Lift preflight is not passed")
        require(smoke.get("state") == "passed", "Lift evaluation smoke test is not passed")
        require(shutil.disk_usage(ROOT).free >= 20 * 1024**3, "Less than 20 GiB free disk space")

        train_dir = Path(item["train_dir"])
        eval_dir = Path(item["evaluation_dir"])
        require(not train_dir.exists(), f"Lift training directory already exists: {train_dir}")
        require(not eval_dir.exists(), f"Lift evaluation directory already exists: {eval_dir}")
        require(serial_queue_pids(), "The Transport serial queue is not active")

        atomic_json(
            ROOT / "PARALLEL_EXECUTION_PLAN.json",
            {
                "state": "started",
                "tasks_running_in_parallel": ["transport", "lift"],
                "lift_train_dir": str(train_dir),
                "lift_eval_dir": str(eval_dir),
                "duplicate_prevention": (
                    "The serial queue refuses an existing Lift train directory and exits before relaunch; "
                    "this coordinator then evaluates Lift and finalizes the queue."
                ),
                "transport_evaluation_priority": "Lift receives SIGSTOP while Transport evaluates",
                "started_at": now(),
            },
        )

        execute_training(
            [
                PYTHON,
                queue.SPECS[TASK]["source"] / "train_visual_dsrl_125k.py",
                "--config",
                item["config"],
                "--run-dir",
                train_dir,
            ],
            ROOT / TASK / "train.log",
        )

        complete = read_json(train_dir / "COMPLETED.json")
        manifest = read_json(train_dir / "RUN_MANIFEST.json")
        require(complete.get("state") == "complete" and complete["sb3_timesteps"] == 125000,
                "Lift formal training is incomplete")
        require(manifest["base_policy_sha256"] == item["student_sha256"],
                "Lift training used the wrong student policy")
        require(manifest["algorithm"] == "dsrl_na" and manifest["prior_2k_reused"] is False,
                "Lift training lineage is wrong")
        model = train_dir / "final_model.zip"
        require(model.is_file() and model.stat().st_size > 1_000_000, "Lift final model is missing")

        wait_for_transport_handoff()
        queue.verify_inputs(TASK, plan)
        eval_dir.mkdir()
        execute_evaluation("dp", item)
        execute_evaluation("dsrl", item)
        summary = queue.audit_evaluation(TASK, item)
        status("complete", result=summary)
        atomic_json(ROOT / TASK / "PARALLEL_COMPLETED.json", summary)
        finalize_root(summary)


def main():
    try:
        run()
    except Exception as exc:
        failure = {
            "task": TASK,
            "stage": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "updated_at": now(),
        }
        atomic_json(ROOT / TASK / "PARALLEL_FAILED.json", failure)
        atomic_json(ROOT / TASK / "PARALLEL_STATUS.json", failure)
        raise


if __name__ == "__main__":
    main()

"""Sequential four-task visual-student training and evaluation queue."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path("/home/yrz/dual_rgb_dp_distill_four_task")
CAN_ROOT = Path("/home/yrz/dual_rgb_dp_distill")
PYTHON = Path("/home/yrz/Transport/work/envs/dsrl39/bin/python")
SOURCE = CAN_ROOT / "source/dppo"
CAN_MODEL = CAN_ROOT / "runs/formal_300e_seed42_repeat_20261111/checkpoint/state_300.pt"
CAN_EVAL = CAN_ROOT / "eval/student_visual_dp_200_20261113/COMPLETED.json"
CAN_DSRL_RUN = Path("/home/yrz/visual_dsrl_na/runs/can_visual_dsrl_na_distilled_student_125k_seed1_v1")
CAN_DSRL_EVALUATOR = Path("/home/yrz/visual_dsrl_na/eval_scripts/visual_paired_eval_200.py")
CAN_DSRL_CONFIG = Path("/home/yrz/visual_dsrl_na/source/visual_dsrl_can_distilled_student.yaml")
ACTIVE_CAN_DSRL_PID = 10847
SPECS = {
    "square": {
        "visual_model": "/home/yrz/square_visual_dp_dsrl/runs/square_dual_rgb_pretrain_mlp_ta4_td100/2026-09-24_18-54-28_42/checkpoint/state_2000.pt",
        "obs_dim": 9, "action_dim": 7, "horizon": 4, "batch_size": 256,
    },
    "lift": {
        "visual_model": "/home/yrz/lift_transport_visual/lift/runs/dp/checkpoint/state_2000.pt",
        "obs_dim": 9, "action_dim": 7, "horizon": 4, "batch_size": 256,
    },
    "transport": {
        "visual_model": "/home/yrz/lift_transport_visual/transport/runs/dp/checkpoint/state_2000.pt",
        "obs_dim": 18, "action_dim": 14, "horizon": 8, "batch_size": 128,
    },
}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    hash_value = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hash_value.update(chunk)
    return hash_value.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def check_can():
    if not CAN_MODEL.is_file() or not CAN_EVAL.is_file():
        raise FileNotFoundError("The verified Can student or its 200-rollout audit is missing")
    evaluation = json.loads(CAN_EVAL.read_text())
    if evaluation.get("state") != "complete" or evaluation.get("distilled_visual_dp", {}).get("num_episodes") != 200:
        raise ValueError("Can student 200-rollout audit is not complete")
    model_hash = digest(CAN_MODEL)
    if model_hash != evaluation["base_policy_sha256"]:
        raise ValueError("Can student checkpoint differs from the audited 200-rollout model")
    destination = ROOT / "models/can_student_state_300.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and digest(destination) != model_hash:
        raise ValueError("Existing Can model in four-task folder has a different hash")
    if not destination.exists():
        shutil.copy2(CAN_MODEL, destination)
    return {"checkpoint": str(destination), "sha256": model_hash,
            "source": str(CAN_MODEL), "evaluation": str(CAN_EVAL),
            "experiment": "distilled_visual_dp_without_dsrl"}


def gpu_ready():
    result = subprocess.run(
        ["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    busy = any(line.strip().isdigit() for line in result.stdout.splitlines())
    memory = subprocess.check_output(
        ["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=memory.free",
         "--format=csv,noheader,nounits"], text=True,
    )
    free_mib = int(memory.strip().splitlines()[0])
    return not busy and free_mib >= 6500, free_mib


def wait_for_gpu():
    deadline = time.time() + 36 * 3600
    while time.time() < deadline:
        try:
            os.kill(ACTIVE_CAN_DSRL_PID, 0)
            can_running = "train_visual_dsrl_125k.py" in Path(
                f"/proc/{ACTIVE_CAN_DSRL_PID}/cmdline"
            ).read_bytes().decode(errors="replace")
        except (OSError, FileNotFoundError):
            can_running = False
        idle, free_mib = gpu_ready()
        atomic_json(ROOT / "QUEUE_STATUS.json", {
            "stage": "waiting_for_can_student_dsrl_gpu", "updated_at": now(),
            "can_dsrl_process_running": can_running, "gpu_ready": idle,
            "gpu_free_mib": free_mib, "required_free_mib": 6500,
        })
        if not can_running and idle:
            time.sleep(30)
            if gpu_ready()[0]:
                return
        time.sleep(60)
    raise TimeoutError("GPU was not idle within 36 hours; no student training started")


def execute(argv, log_path, cwd=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": ".",
           "CUDA_VISIBLE_DEVICES": "0", "MUJOCO_GL": "egl",
           "PYOPENGL_PLATFORM": "egl", "MPLBACKEND": "Agg",
           "D4RL_SUPPRESS_IMPORT_ERROR": "1", "WANDB_MODE": "disabled",
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, (
        "/home/yrz/.mujoco/mujoco210/bin", "/usr/lib/wsl/lib",
        "/usr/lib/nvidia", os.environ.get("LD_LIBRARY_PATH", ""))))
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND=" + " ".join(str(part) for part in argv) + "\n")
        log.flush()
        result = subprocess.run(
            [str(part) for part in argv], cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
            env=env,
        )
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); see {log_path}")


def train(task, data_path, run_dir, epochs, batch_size):
    spec = SPECS[task]
    if run_dir.exists():
        raise FileExistsError(run_dir)
    run_dir.mkdir(parents=True)
    arguments = [
        PYTHON, "script/run.py", f"--config-path={CAN_ROOT}",
        "--config-name=dual_rgb_distill", f"logdir={run_dir}",
        f"train_dataset_path={data_path}", "train_dataset.split=all",
        "train_dataset.device=cpu", f"train.n_epochs={epochs}",
        f"train.batch_size={batch_size}", "train.learning_rate=1e-5",
        "train.teacher_loss_weight=0.25", f"train.save_model_freq={epochs}",
        f"train.lr_scheduler.first_cycle_steps={epochs}",
        f"model.network_path={spec['visual_model']}",
        f"obs_dim={spec['obs_dim']}", f"action_dim={spec['action_dim']}",
        f"horizon_steps={spec['horizon']}",
        f"shape_meta.obs.state.shape=[{spec['obs_dim']}]",
        f"shape_meta.action.shape=[{spec['action_dim']}]",
    ]
    execute(arguments, run_dir / "train.log", SOURCE)
    checkpoint = run_dir / "checkpoint" / f"state_{epochs}.pt"
    if not checkpoint.is_file() or checkpoint.stat().st_size < 1_000_000:
        raise ValueError(f"Student training did not produce a valid checkpoint: {checkpoint}")
    return checkpoint


def evaluate_can_dsrl():
    complete_path = CAN_DSRL_RUN / "COMPLETED.json"
    if not complete_path.is_file():
        raise RuntimeError("Can student DP+DSRL training ended without COMPLETED.json")
    complete = json.loads(complete_path.read_text())
    model_path = CAN_DSRL_RUN / "final_model.zip"
    if (complete.get("state") != "complete" or complete.get("sb3_timesteps") != 125000
            or complete.get("final_model") != str(model_path) or not model_path.is_file()):
        raise ValueError("Can student DP+DSRL final checkpoint is incomplete")

    eval_dir = ROOT / "can/eval/distilled_student_plus_dsrl_200"
    summary_path = eval_dir / "COMPLETED.json"
    if not summary_path.is_file():
        eval_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(ROOT / "QUEUE_STATUS.json", {
            "stage": "evaluating_can_distilled_student_plus_dsrl_200",
            "model_path": str(model_path), "updated_at": now(),
        })
        execute([
            PYTHON, CAN_DSRL_EVALUATOR, "--task", "can", "--config", CAN_DSRL_CONFIG,
            "--model", model_path, "--output-dir", eval_dir,
            "--n-envs", "10", "--n-episodes", "200", "--seed", "42",
        ], eval_dir / "evaluate.log")
    summary = json.loads(summary_path.read_text())
    if (summary.get("state") != "complete" or not summary.get("same_initial_states_verified")
            or not summary.get("one_decode_and_physical_forwarding_verified")
            or summary.get("visual_dp", {}).get("num_episodes") != 200
            or summary.get("visual_dsrl", {}).get("num_episodes") != 200
            or summary.get("model_sha256") != digest(model_path)
            or summary.get("base_policy_sha256") != digest(CAN_MODEL)):
        raise ValueError("Can student DP+DSRL 200-rollout audit failed")
    previous = json.loads((CAN_ROOT / "eval/student_visual_dp_200_20261113/distilled_visual_dp_result.json").read_text())
    current = json.loads((eval_dir / "visual_dp_result.json").read_text())
    state_key = lambda item: (item["env_index"], item["env_episode_index"])
    old_states = {state_key(item): item["initial_state_sha256"] for item in previous["episodes"]}
    new_states = {state_key(item): item["initial_state_sha256"] for item in current["episodes"]}
    if len(old_states) != 200 or old_states != new_states:
        raise ValueError("Can DSRL evaluation initial states differ from prior student DP test")
    return {"path": str(summary_path), "model_path": str(model_path),
            "model_sha256": digest(model_path),
            "student_dp_successes": summary["visual_dp"]["successes"],
            "student_dp_plus_dsrl_successes": summary["visual_dsrl"]["successes"],
            "same_initial_states_verified": True}


def run_task(task):
    spec = SPECS[task]
    if not gpu_ready()[0]:
        raise RuntimeError(f"GPU not available before {task} teacher-label stage")
    if shutil.disk_usage(ROOT).free < 20 * 1024**3:
        raise RuntimeError("Less than 20 GiB free disk space before student run")
    task_root = ROOT / task
    task_root.mkdir(parents=True, exist_ok=True)
    status_path = task_root / "STATUS.json"
    status = {"task": task, "experiment": "distilled_visual_dp_without_dsrl",
              "started_at": now(), "stage": "teacher_labels"}
    atomic_json(status_path, status)
    try:
        execute([PYTHON, CAN_ROOT / "prepare_multitask_labels.py", task,
                 "--output-root", ROOT], task_root / "teacher_labels.log")
        data_path = task_root / "data/teacher_train.npz"
        label_manifest = json.loads((task_root / "data/teacher_train.manifest.json").read_text())
        if label_manifest["status"] != "complete" or label_manifest["valid_teacher_fraction"] < 0.90:
            raise ValueError("Teacher-label audit failed")
        status["stage"] = "training"
        status["label_manifest"] = str(task_root / "data/teacher_train.manifest.json")
        atomic_json(status_path, status)
        checkpoint = train(task, data_path, task_root / "runs/student_300e_seed42", 300, spec["batch_size"])
        destination = ROOT / "models" / f"{task}_student_state_300.pt"
        if destination.exists():
            raise FileExistsError(destination)
        shutil.copy2(checkpoint, destination)
        if digest(destination) != digest(checkpoint):
            raise ValueError("Collected student checkpoint hash mismatch")
        status["stage"] = "evaluating_200_rollouts"
        status["model"] = {"path": str(destination), "sha256": digest(destination),
                           "source": str(checkpoint), "visual_initialization": spec["visual_model"]}
        atomic_json(status_path, status)
        eval_dir = task_root / "eval/student_visual_dp_200"
        execute([PYTHON, CAN_ROOT / "evaluate_multitask_student.py", task,
                 "--checkpoint", destination, "--output-dir", eval_dir,
                 "--episodes", "200"], task_root / "evaluate_200.log")
        result = json.loads((eval_dir / "student_visual_dp_result.json").read_text())
        if result["num_episodes"] != 200 or not result["same_initial_states_verified"]:
            raise ValueError("200-rollout audit failed")
        status.update({"stage": "complete", "finished_at": now(),
                       "evaluation": {"path": str(eval_dir / "student_visual_dp_result.json"),
                                      "successes": result["successes"],
                                      "success_rate": result["success_rate"]}})
        atomic_json(status_path, status)
        return status
    except Exception as error:
        status.update({"stage": "failed", "failed_at": now(), "error": str(error)})
        atomic_json(status_path, status)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("register-can", "smoke", "full"), required=True)
    parser.add_argument("--task", choices=SPECS)
    args = parser.parse_args()
    can = check_can()
    atomic_json(ROOT / "RESULTS_INDEX.json", {
        "experiment_groups": {
            "distilled_visual_dp": "models/*_student_state_300.pt and per-task eval/student_visual_dp_200",
            "distilled_visual_dp_plus_dsrl": "/home/yrz/visual_dsrl_na/runs/can_visual_dsrl_na_distilled_student_125k_seed1_v1",
            "direct_visual_dp_plus_dsrl": "/home/yrz/visual_dsrl_na/eval/visual_dp_dsrl_200_physical_20261109 and /home/yrz/lift_transport_visual/*/eval",
        },
        "can": can,
        **{task: {"path": str(ROOT / task / "STATUS.json")} for task in SPECS},
        "updated_at": now(),
    })
    if args.mode == "register-can":
        print(json.dumps(can, indent=2))
        return
    if args.mode == "smoke":
        if not args.task:
            parser.error("--task is required for smoke mode")
        dataset = ROOT / "preflight" / ("smoke32_official_sac" if args.task == "transport" else "smoke1") / args.task / "data/teacher_train.npz"
        suffix = "_official_sac" if args.task == "transport" else ""
        checkpoint = train(args.task, dataset, ROOT / "preflight" / f"train_smoke_{args.task}{suffix}", 1,
                           4 if args.task == "transport" else 1)
        print(json.dumps({"task": args.task, "checkpoint": str(checkpoint), "sha256": digest(checkpoint)}))
        return
    wait_for_gpu()
    can_dsrl_evaluation = evaluate_can_dsrl()
    index_path = ROOT / "RESULTS_INDEX.json"
    index = json.loads(index_path.read_text())
    index["can_student_dp_plus_dsrl"] = {
        **can_dsrl_evaluation,
        "experiment": "distilled_visual_dp_plus_dsrl_na",
    }
    index["updated_at"] = now()
    atomic_json(index_path, index)
    for task in ("square", "lift", "transport"):
        status = run_task(task)
        index_path = ROOT / "RESULTS_INDEX.json"
        index = json.loads(index_path.read_text())
        index[task] = {"model": status["model"], "evaluation": status["evaluation"],
                       "status": str(ROOT / task / "STATUS.json"),
                       "experiment": "distilled_visual_dp_without_dsrl"}
        index["updated_at"] = now()
        atomic_json(index_path, index)
        print(json.dumps({"task": task, "stage": status["stage"],
                          "evaluation": status["evaluation"]}), flush=True)
    atomic_json(ROOT / "COMPLETED.json", {"status": "complete", "finished_at": now(),
                                          "tasks": ("can", "square", "lift", "transport")})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        atomic_json(ROOT / "QUEUE_STATUS.json", {
            "stage": "failed", "updated_at": now(), "error": str(error),
        })
        raise

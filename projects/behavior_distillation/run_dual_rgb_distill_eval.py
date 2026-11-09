#!/usr/bin/env python3
"""Run isolated, protocol-matched evaluation for a distilled dual-RGB Can DP."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone


ROOT = Path("/home/yrz/dual_rgb_dp_distill")
CLEAN_ROOT = Path("/home/yrz/dual_rgb_dp_clean")
CLEAN_SOURCE = CLEAN_ROOT / "source"
CLEAN_DPPO = CLEAN_SOURCE / "dppo"
CONFIG = ROOT / "dual_rgb_distill_eval.yaml"
PYTHON = Path("/home/yrz/Transport/work/envs/dsrl39/bin/python")
RUN_SCRIPT = CLEAN_DPPO / "script/run.py"
ENV_CONFIG = CLEAN_ROOT / "dual_rgb_can_env.json"
NORMALIZATION = CLEAN_ROOT / "data/robomimic/can-dual-rgb/normalization.npz"
EVAL_ROOT = ROOT / "eval"
MUJOCO_HOME = Path("/home/yrz/.mujoco/mujoco210")
MUJOCO_LIBRARY_DIRS = [
    MUJOCO_HOME / "bin",
    Path("/usr/lib/wsl/lib"),
    Path("/usr/lib/nvidia"),
]

EXPECTED_DSRL_COMMIT = "8d21b9cf55459f022c0e769bca1343edd9d30e5a"
EXPECTED_DPPO_COMMIT = "86ce51834055c02f9013e60dd4c4275606d82df7"
EXPECTED_ENV_SHA256 = "86ea7b9582bc24c80afba526508db4e2cd27f5d5e01102de1a7726e228e831c1"
EXPECTED_NORMALIZATION_SHA256 = (
    "227e0f79a7b4fcb4974e90b89919a84e41dfbcedebf52bd6def0737a2bd3a61f"
)
BASE_SEED = 42
WORKER_SEEDS = list(range(BASE_SEED, BASE_SEED + 10))

MODE_OVERRIDES = {
    "smoke": {
        "env.n_envs": 1,
        "n_steps": 1,
        "render_num": 0,
        "env.save_video": False,
        "expected_episodes": 0,
        "episodes_per_worker": 0,
    },
    "metric50": {
        "env.n_envs": 10,
        "n_steps": 375,
        "render_num": 0,
        "env.save_video": False,
        "expected_episodes": 50,
        "episodes_per_worker": 5,
    },
    "video10": {
        "env.n_envs": 10,
        "n_steps": 75,
        "render_num": 10,
        "env.save_video": True,
        "expected_episodes": 10,
        "episodes_per_worker": 1,
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def command_output(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def git_commit(repo: Path) -> str:
    return command_output("git", "-C", str(repo), "rev-parse", "HEAD")


def require_clean_evaluator() -> dict:
    required = [CONFIG, PYTHON, RUN_SCRIPT, ENV_CONFIG, NORMALIZATION]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Required evaluation files are missing: {missing}")
    mujoco_library = MUJOCO_HOME / "bin/libmujoco210.so"
    if not mujoco_library.is_file():
        raise RuntimeError(f"MuJoCo library is missing: {mujoco_library}")

    dsrl_commit = git_commit(CLEAN_SOURCE)
    dppo_commit = git_commit(CLEAN_DPPO)
    if dsrl_commit != EXPECTED_DSRL_COMMIT:
        raise RuntimeError(f"Unexpected clean DSRL commit: {dsrl_commit}")
    if dppo_commit != EXPECTED_DPPO_COMMIT:
        raise RuntimeError(f"Unexpected clean DPPO commit: {dppo_commit}")

    tracked_diff = subprocess.run(
        ["git", "-C", str(CLEAN_DPPO), "diff", "--quiet"], check=False
    ).returncode
    if tracked_diff != 0:
        raise RuntimeError("Clean DPPO evaluator has tracked modifications")

    env_sha = sha256(ENV_CONFIG)
    normalization_sha = sha256(NORMALIZATION)
    if env_sha != EXPECTED_ENV_SHA256:
        raise RuntimeError(f"Environment config hash mismatch: {env_sha}")
    if normalization_sha != EXPECTED_NORMALIZATION_SHA256:
        raise RuntimeError(f"Normalization hash mismatch: {normalization_sha}")

    return {
        "dsrl_commit": dsrl_commit,
        "dppo_commit": dppo_commit,
        "env_config": {"path": str(ENV_CONFIG), "sha256": env_sha},
        "normalization": {
            "path": str(NORMALIZATION),
            "sha256": normalization_sha,
        },
        "eval_config": {"path": str(CONFIG), "sha256": sha256(CONFIG)},
    }


def require_distill_checkpoint(path: Path) -> dict:
    resolved = path.expanduser().resolve(strict=True)
    root_resolved = ROOT.resolve(strict=True)
    if os.path.commonpath([str(resolved), str(root_resolved)]) != str(root_resolved):
        raise RuntimeError(f"Checkpoint must stay under {ROOT}: {resolved}")
    if not resolved.is_file():
        raise RuntimeError(f"Checkpoint is not a file: {resolved}")

    import torch

    checkpoint = torch.load(resolved, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "ema" not in checkpoint:
        raise RuntimeError("Checkpoint must contain the DPPO 'ema' state dict")
    ema = checkpoint["ema"]
    expected_shapes = {
        "network.backbone.vit.patch_embed.embed.0.weight": (128, 3, 8, 8),
        "network.compress1.weight": (1, 128, 128),
        "network.compress2.weight": (1, 128, 128),
        "network.time_embedding.1.weight": (64, 32),
        "network.mlp_mean.layers.0.weight": (512, 325),
        "network.mlp_mean.layers.2.weight": (28, 512),
    }
    for key, expected in expected_shapes.items():
        if key not in ema:
            raise RuntimeError(f"Checkpoint EMA is missing {key}")
        actual = tuple(ema[key].shape)
        if actual != expected:
            raise RuntimeError(f"Unexpected shape for {key}: {actual}, expected {expected}")

    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": sha256(resolved),
        "epoch": int(checkpoint["epoch"]) if "epoch" in checkpoint else None,
        "ema_tensor_count": len(ema),
    }


def hydra_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_command(checkpoint: Path, output_dir: Path, mode: str) -> list[str]:
    settings = MODE_OVERRIDES[mode]
    overrides = {
        "name": f"can_dual_rgb_distill_{mode}",
        "base_policy_path": str(checkpoint),
        "logdir": str(output_dir),
        **{key: value for key, value in settings.items() if not key.startswith("expected_") and key != "episodes_per_worker"},
    }
    return [
        str(PYTHON),
        str(RUN_SCRIPT),
        f"--config-path={ROOT}",
        "--config-name=dual_rgb_distill_eval",
        *[f"{key}={hydra_value(value)}" for key, value in overrides.items()],
    ]


def load_result(path: Path, expected_episodes: int) -> dict:
    import numpy as np

    if not path.is_file():
        raise RuntimeError(f"Evaluation did not create {path}")
    with np.load(path, allow_pickle=False) as data:
        result = {
            "num_episode": int(data["num_episode"].item()),
            "success_rate": float(data["eval_success_rate"].item()),
            "avg_episode_reward": float(data["eval_episode_reward"].item()),
            "avg_best_reward": float(data["eval_best_reward"].item()),
            "elapsed_seconds": float(data["time"].item()),
        }
    if result["num_episode"] != expected_episodes:
        raise RuntimeError(
            f"Expected {expected_episodes} completed episodes, got {result['num_episode']}"
        )
    if not all(math.isfinite(value) for value in result.values() if isinstance(value, float)):
        raise RuntimeError(f"Evaluation result contains non-finite values: {result}")
    if expected_episodes:
        result["success_count"] = int(round(result["success_rate"] * expected_episodes))
    return result


def probe_video(path: Path) -> dict:
    raw = command_output(
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,size:stream=codec_name,codec_type,width,height,pix_fmt,avg_frame_rate",
        "-of",
        "json",
        str(path),
    )
    probe = json.loads(raw)
    video_streams = [
        stream for stream in probe.get("streams", []) if stream.get("codec_type") == "video"
    ]
    if len(video_streams) != 1:
        raise RuntimeError(f"Expected one video stream in {path}, found {len(video_streams)}")
    duration = float(probe["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"Invalid video duration for {path}: {duration}")
    stream = video_streams[0]
    if int(stream.get("width", 0)) <= 0 or int(stream.get("height", 0)) <= 0:
        raise RuntimeError(f"Invalid video dimensions for {path}: {stream}")
    return {
        "duration_seconds": duration,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "stream": stream,
    }


def concat_video10(mode_dir: Path) -> dict:
    render_dir = mode_dir / "render"
    parts = [render_dir / f"eval_trial-{index}.mp4" for index in range(10)]
    missing = [str(path) for path in parts if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Expected ten non-empty rollout videos; missing: {missing}")

    part_records = []
    total_duration = 0.0
    for path in parts:
        probe = probe_video(path)
        total_duration += probe["duration_seconds"]
        part_records.append({"name": path.name, **probe})

    concat_list = mode_dir / "concat_10_rollouts.txt"
    concat_list.write_text(
        "".join(f"file '{str(path).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n" for path in parts),
        encoding="utf-8",
    )
    final_video = mode_dir / "rollouts_10_merged.mp4"
    partial_video = mode_dir / ".rollouts_10_merged.partial.mp4"
    if final_video.exists() or partial_video.exists():
        raise RuntimeError(f"Refusing to overwrite an existing merged video in {mode_dir}")

    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-map",
            "0:v:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(partial_video),
        ],
        check=True,
    )
    merged_probe = probe_video(partial_video)
    tolerance = max(1.0, total_duration * 0.02)
    if abs(merged_probe["duration_seconds"] - total_duration) > tolerance:
        raise RuntimeError(
            "Merged-video duration does not match the sum of the ten rollouts: "
            f"{merged_probe['duration_seconds']} versus {total_duration}"
        )
    stream = merged_probe["stream"]
    if stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p":
        raise RuntimeError(f"Merged video is not PowerPoint-compatible H.264 yuv420p: {stream}")
    os.replace(partial_video, final_video)
    merged_probe = probe_video(final_video)

    # Delete only the ten exact temporary rollout files after the merged file passes validation.
    for path in parts:
        path.unlink()
    concat_list.unlink()
    try:
        render_dir.rmdir()
    except OSError:
        pass
    remaining_mp4 = sorted(str(path) for path in mode_dir.rglob("*.mp4"))
    if remaining_mp4 != [str(final_video)]:
        raise RuntimeError(f"Unexpected MP4 population after cleanup: {remaining_mp4}")

    return {
        "path": str(final_video),
        **merged_probe,
        "input_count": 10,
        "input_duration_seconds": total_duration,
        "individual_rollout_files_deleted": True,
        "inputs": part_records,
    }


def run_mode(
    mode: str,
    checkpoint: Path,
    checkpoint_info: dict,
    evaluator_info: dict,
    run_root: Path,
) -> dict:
    settings = MODE_OVERRIDES[mode]
    mode_dir = run_root / mode
    mode_dir.mkdir(parents=False, exist_ok=False)
    command = build_command(checkpoint, mode_dir, mode)
    launcher_log = mode_dir / "launcher.log"
    started = time.monotonic()
    started_utc = utc_now()

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(CLEAN_DPPO) + os.pathsep + environment.get(
        "PYTHONPATH", ""
    )
    environment["MUJOCO_GL"] = "egl"
    environment["PYOPENGL_PLATFORM"] = "egl"
    environment["MPLBACKEND"] = "Agg"
    environment["MUJOCO_PY_MUJOCO_PATH"] = str(MUJOCO_HOME)
    inherited_library_dirs = [
        item for item in environment.get("LD_LIBRARY_PATH", "").split(os.pathsep) if item
    ]
    library_dirs = [str(path) for path in MUJOCO_LIBRARY_DIRS]
    environment["LD_LIBRARY_PATH"] = os.pathsep.join(
        dict.fromkeys(library_dirs + inherited_library_dirs)
    )
    environment["D4RL_SUPPRESS_IMPORT_ERROR"] = "1"
    environment["WANDB_MODE"] = "disabled"

    with launcher_log.open("x", encoding="utf-8") as stream:
        stream.write("COMMAND=" + json.dumps(command) + "\n")
        stream.write(
            "EVALUATION_ENV="
            + json.dumps(
                {
                    key: environment[key]
                    for key in (
                        "LD_LIBRARY_PATH",
                        "MPLBACKEND",
                        "MUJOCO_GL",
                        "MUJOCO_PY_MUJOCO_PATH",
                        "PYOPENGL_PLATFORM",
                    )
                },
                sort_keys=True,
            )
            + "\n"
        )
        stream.flush()
        completed = subprocess.run(
            command,
            cwd=CLEAN_DPPO,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )

    manifest = {
        "status": "failed" if completed.returncode else "evaluating_outputs",
        "mode": mode,
        "created_utc": utc_now(),
        "started_utc": started_utc,
        "wall_seconds": time.monotonic() - started,
        "returncode": completed.returncode,
        "command": command,
        "checkpoint": checkpoint_info,
        "evaluator": evaluator_info,
        "protocol": {
            "base_seed": BASE_SEED,
            "worker_seeds": WORKER_SEEDS[: int(settings["env.n_envs"])],
            "n_envs": int(settings["env.n_envs"]),
            "action_chunk_steps": 4,
            "n_steps": int(settings["n_steps"]),
            "max_episode_steps": 300,
            "expected_episodes": int(settings["expected_episodes"]),
            "episodes_per_worker_rng_stream": int(settings["episodes_per_worker"]),
        },
    }
    if completed.returncode:
        atomic_json(mode_dir / "MANIFEST.json", manifest)
        raise RuntimeError(f"{mode} evaluator exited with code {completed.returncode}")

    manifest["result"] = load_result(
        mode_dir / "result.npz", int(settings["expected_episodes"])
    )
    if mode == "video10":
        manifest["video"] = concat_video10(mode_dir)
    manifest["status"] = "pass"
    atomic_json(mode_dir / "MANIFEST.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a distilled dual-RGB DP with the clean baseline protocol. "
            "No GPU work is performed unless this runner is explicitly invoked."
        )
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--mode", choices=["smoke", "metric50", "video10", "all"], default="all"
    )
    parser.add_argument(
        "--run-name",
        help="Optional output name under dual_rgb_dp_distill/eval; defaults to checkpoint name plus hash.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate inputs and print commands without starting evaluation."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    evaluator_info = require_clean_evaluator()
    checkpoint_info = require_distill_checkpoint(args.checkpoint)
    checkpoint = Path(checkpoint_info["path"])
    modes = ["smoke", "metric50", "video10"] if args.mode == "all" else [args.mode]

    default_name = f"{checkpoint.stem}-{checkpoint_info['sha256'][:12]}"
    run_name = args.run_name or default_name
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_name):
        raise RuntimeError(f"Unsafe run name: {run_name!r}")
    run_root = EVAL_ROOT / run_name

    commands = {
        mode: build_command(checkpoint, run_root / mode, mode) for mode in modes
    }
    if args.dry_run:
        print(json.dumps({"run_root": str(run_root), "commands": commands}, indent=2))
        return 0
    if run_root.exists():
        raise RuntimeError(f"Refusing to overwrite existing evaluation output: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)

    run_manifest = {
        "status": "running",
        "created_utc": utc_now(),
        "run_root": str(run_root),
        "checkpoint": checkpoint_info,
        "evaluator": evaluator_info,
        "requested_mode": args.mode,
        "modes": {},
    }
    atomic_json(run_root / "RUN_MANIFEST.json", run_manifest)
    try:
        for mode in modes:
            run_manifest["modes"][mode] = run_mode(
                mode, checkpoint, checkpoint_info, evaluator_info, run_root
            )
            atomic_json(run_root / "RUN_MANIFEST.json", run_manifest)
    except Exception as exc:
        run_manifest["status"] = "failed"
        run_manifest["error"] = f"{type(exc).__name__}: {exc}"
        atomic_json(run_root / "RUN_MANIFEST.json", run_manifest)
        raise

    run_manifest["status"] = "pass"
    run_manifest["completed_utc"] = utc_now()
    atomic_json(run_root / "RUN_MANIFEST.json", run_manifest)
    print(json.dumps(run_manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"EVALUATION_FAILED: {type(error).__name__}: {error}", file=sys.stderr)
        raise

#!/usr/bin/env python3
"""Generate dual-RGB distillation samples from the frozen Can DSRL-NA teacher.

The source HDF5 uses a different 14-D object ordering from the low-dimensional
teacher.  Each sample is therefore mapped to the teacher's 23-D observation,
labelled with a complete four-action chunk, and converted through raw action
space into the visual student's normalization.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Optional

os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

REPO = Path("/home/yrz/Can/src/dsrl_official_pristine")
for import_root in (REPO / "stable-baselines3", REPO / "dppo", REPO):
    sys.path.insert(0, str(import_root))

import cv2
import h5py
import numpy as np
from omegaconf import OmegaConf
import torch
from stable_baselines3 import DSRL

from utils import load_base_policy


CAN_ROOT = Path("/home/yrz/Can")
PREFLIGHT_PATH = CAN_ROOT / "LATEST_PREFLIGHT.json"
LATEST_STATE_PATH = (
    CAN_ROOT
    / "stage3_official_dsrl_na_can_seed1_formal_paper_1m"
    / "LATEST_STATE.json"
)
DEFAULT_HDF5 = Path(
    "/home/yrz/dual_rgb_dp_clean/data/image_agentview_eyeinhand.hdf5"
)
DEFAULT_STUDENT_NORM = Path(
    "/home/yrz/dual_rgb_dp_clean/data/robomimic/can-dual-rgb/normalization.npz"
)
DEFAULT_SPLIT_REPORT = Path(
    "/home/yrz/dual_rgb_dp_clean/data/robomimic/can-dual-rgb/conversion_report.json"
)
DEFAULT_OUTPUT = Path(
    "/home/yrz/dual_rgb_dp_distill/data/can_dual_rgb_dsrl_teacher_full.npz"
)

CAMERA_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
PROPRIO_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
HORIZON = 4
ACTION_DIM = 7
PROPRIO_DIM = 9
OBJECT_DIM = 14
TEACHER_OBS_DIM = 23
IMAGE_SIZE = 96

# HDF5 object order:
#   [relative_position(3), relative_quaternion(4), object_position(3),
#    object_quaternion(4)]
# Teacher object order:
#   [object_position(3), object_quaternion(4), relative_position(3),
#    relative_quaternion(4)]
OBJECT_PERMUTATION = np.asarray(
    [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6], dtype=np.int64
)
FULL_STATE_PERMUTATION = np.asarray(
    list(range(PROPRIO_DIM))
    + [PROPRIO_DIM + int(index) for index in OBJECT_PERMUTATION],
    dtype=np.int64,
)


class InferenceDSRL(DSRL):
    """Compatibility subclass used when the final training model was saved."""

    def __init__(self, *args, diffusion_act_dim=None, **kwargs):
        if diffusion_act_dim is None:
            diffusion_act_dim = (1, 1)
        super().__init__(*args, diffusion_act_dim=diffusion_act_dim, **kwargs)

    def _get_torch_save_params(self):
        state_dicts, variables = super()._get_torch_save_params()
        state_dicts = list(state_dicts)
        if "critic_noise.optimizer" not in state_dicts:
            state_dicts.append("critic_noise.optimizer")
        return state_dicts, variables


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path.resolve()),
        "bytes": int(path.stat().st_size),
        "sha256": file_sha256(path),
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def sorted_demos(handle: h5py.File) -> list[str]:
    return sorted(handle["data"].keys(), key=lambda name: int(name.split("_")[-1]))


def normalize(values: np.ndarray, minimum: np.ndarray, maximum: np.ndarray) -> np.ndarray:
    return (
        2.0 * (values - minimum) / (maximum - minimum + 1e-6) - 1.0
    ).astype(np.float32)


def unnormalize_action(
    values: np.ndarray, minimum: np.ndarray, maximum: np.ndarray
) -> np.ndarray:
    return ((values + 1.0) * 0.5 * (maximum - minimum) + minimum).astype(
        np.float32
    )


def load_normalization(path: Path, obs_dim: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        required = ("obs_min", "obs_max", "action_min", "action_max")
        missing = [key for key in required if key not in payload.files]
        if missing:
            raise KeyError(f"{path}: missing normalization keys {missing}")
        result = {key: np.asarray(payload[key], dtype=np.float32) for key in required}
    expected = {
        "obs_min": (obs_dim,),
        "obs_max": (obs_dim,),
        "action_min": (ACTION_DIM,),
        "action_max": (ACTION_DIM,),
    }
    for key, shape in expected.items():
        if result[key].shape != shape:
            raise ValueError(f"{path}: {key} shape {result[key].shape}, expected {shape}")
        if not np.isfinite(result[key]).all():
            raise ValueError(f"{path}: {key} contains NaN/Inf")
    return result


def normalization_manifest(values: dict[str, np.ndarray]) -> dict[str, list[float]]:
    return {key: values[key].astype(np.float64).tolist() for key in sorted(values)}


def configure_teacher(preflight: dict[str, Any], device: str):
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver(
        "now", lambda pattern: datetime.now().strftime(pattern), replace=True
    )
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    cfg = OmegaConf.load(REPO / "cfg" / "robomimic" / "dsrl_can.yaml")
    OmegaConf.resolve(cfg)
    cfg.base_policy_path = preflight["artifacts"]["base_policy"]["path"]
    cfg.model.network_path = cfg.base_policy_path
    cfg.normalization_path = preflight["artifacts"]["normalization"]["path"]
    cfg.dppo_path = str(REPO / "dppo")
    cfg.device = cfg.model.device = device
    cfg.use_wandb = False
    if cfg.algorithm != "dsrl_na":
        raise ValueError(f"expected dsrl_na, got {cfg.algorithm}")
    if int(cfg.obs_dim) != TEACHER_OBS_DIM:
        raise ValueError(f"teacher obs_dim={cfg.obs_dim}")
    if int(cfg.act_steps) != HORIZON or int(cfg.action_dim) != ACTION_DIM:
        raise ValueError(
            f"teacher action contract is {cfg.act_steps}x{cfg.action_dim}, "
            f"expected {HORIZON}x{ACTION_DIM}"
        )
    return cfg


def verify_declared_artifact(entry: dict[str, Any], label: str) -> Path:
    path = Path(entry["path"])
    actual = artifact(path)
    if int(entry["bytes"]) != actual["bytes"]:
        raise ValueError(f"{label} byte-size mismatch: {actual}")
    if entry["sha256"] != actual["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {actual}")
    print(f"{label}_OK={path} SHA256={actual['sha256']}", flush=True)
    return path


def load_teacher(device: str):
    preflight = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
    state = json.loads(LATEST_STATE_PATH.read_text(encoding="utf-8"))
    if preflight.get("status") != "pass" or preflight.get("algorithm") != "dsrl_na":
        raise ValueError("teacher preflight is not a passing DSRL-NA run")
    if state.get("status") != "pass" or state.get("algorithm") != "dsrl_na":
        raise ValueError("teacher final state is not a passing DSRL-NA run")
    if not state.get("formal_training_complete") or not state.get("evaluation_complete"):
        raise ValueError("teacher final run is incomplete")

    model_path = verify_declared_artifact(state["model"], "TEACHER_DSRL_MODEL")
    base_path = verify_declared_artifact(
        preflight["artifacts"]["base_policy"], "TEACHER_BASE_DP"
    )
    norm_path = verify_declared_artifact(
        preflight["artifacts"]["normalization"], "TEACHER_NORMALIZATION"
    )
    cfg = configure_teacher(preflight, device)
    base_policy = load_base_policy(cfg)
    model = InferenceDSRL.load(
        model_path,
        device=device,
        diffusion_policy=base_policy,
        force_reset=True,
    )
    model.policy.set_training_mode(False)
    if model.diffusion_policy is not base_policy:
        raise RuntimeError("loaded teacher does not retain the frozen base diffusion policy")
    if tuple(model.observation_space.shape) != (TEACHER_OBS_DIM,):
        raise ValueError(f"teacher observation space={model.observation_space.shape}")
    if int(model.diffusion_act_chunk) != HORIZON:
        raise ValueError(f"teacher diffusion_act_chunk={model.diffusion_act_chunk}")
    if int(model.diffusion_act_dim) != ACTION_DIM:
        raise ValueError(f"teacher diffusion_act_dim={model.diffusion_act_dim}")
    return model, model_path, base_path, norm_path, preflight, state


def choose_samples(
    handle: h5py.File, max_samples: Optional[int], demo_limit: Optional[int]
) -> list[tuple[str, np.ndarray]]:
    names = sorted_demos(handle)
    if demo_limit is not None:
        names = names[:demo_limit]
    remaining = max_samples
    selected: list[tuple[str, np.ndarray]] = []
    for name in names:
        length = int(handle["data"][name]["actions"].shape[0])
        count = max(0, length - HORIZON + 1)
        if remaining is not None:
            count = min(count, remaining)
        if count:
            selected.append((name, np.arange(count, dtype=np.int32)))
            if remaining is not None:
                remaining -= count
                if remaining == 0:
                    break
    total = sum(len(starts) for _, starts in selected)
    if total == 0:
        raise ValueError("no complete action chunks were selected")
    if max_samples is not None and total != max_samples:
        raise ValueError(f"requested {max_samples} samples but only found {total}")
    return selected


def load_demo_split(path: Path) -> tuple[set[str], set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    train_demos = set(payload["train_demos"])
    val_demos = set(payload["val_demos"])
    if not train_demos or not val_demos:
        raise ValueError(f"{path}: train/val demo lists must both be non-empty")
    overlap = train_demos & val_demos
    if overlap:
        raise ValueError(f"{path}: train/val overlap: {sorted(overlap)}")
    return train_demos, val_demos


def resize_rgb(image: np.ndarray, image_size: int) -> np.ndarray:
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"invalid RGB image shape {image.shape}")
    if image.shape[:2] != (image_size, image_size):
        image = cv2.resize(
            image, (image_size, image_size), interpolation=cv2.INTER_AREA
        )
    return np.transpose(image, (2, 0, 1)).astype(np.uint8, copy=False)


def load_samples(
    handle: h5py.File,
    selected: list[tuple[str, np.ndarray]],
    student_norm: dict[str, np.ndarray],
    train_demos: set[str],
    val_demos: set[str],
) -> tuple[dict[str, np.ndarray], np.ndarray, list[str]]:
    sample_count = sum(len(starts) for _, starts in selected)
    states = np.empty((sample_count, PROPRIO_DIM), dtype=np.float32)
    images = np.empty(
        (sample_count, len(CAMERA_KEYS) * 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8
    )
    expert_chunks = np.empty(
        (sample_count, HORIZON, ACTION_DIM), dtype=np.float32
    )
    teacher_state_raw = np.empty((sample_count, TEACHER_OBS_DIM), dtype=np.float32)
    demo_id = np.empty((sample_count,), dtype=np.int32)
    start_t = np.empty((sample_count,), dtype=np.int32)
    is_train = np.empty((sample_count,), dtype=np.bool_)
    sample_demo_names: list[str] = []

    cursor = 0
    for name, starts in selected:
        if name not in train_demos and name not in val_demos:
            raise ValueError(f"{name} is absent from the preserved train/val split")
        demo = handle["data"][name]
        obs = demo["obs"]
        action_raw = np.asarray(demo["actions"], dtype=np.float32)
        if action_raw.ndim != 2 or action_raw.shape[1] != ACTION_DIM:
            raise ValueError(f"{name}: invalid actions shape {action_raw.shape}")
        proprio_raw = np.concatenate(
            [np.asarray(obs[key], dtype=np.float32) for key in PROPRIO_KEYS], axis=1
        )
        object_raw = np.asarray(obs["object"], dtype=np.float32)
        if proprio_raw.shape != (action_raw.shape[0], PROPRIO_DIM):
            raise ValueError(f"{name}: invalid proprio shape {proprio_raw.shape}")
        if object_raw.shape != (action_raw.shape[0], OBJECT_DIM):
            raise ValueError(f"{name}: invalid object shape {object_raw.shape}")
        if any(obs[key].shape[0] != action_raw.shape[0] for key in CAMERA_KEYS):
            raise ValueError(f"{name}: image/action length mismatch")

        count = len(starts)
        target = slice(cursor, cursor + count)
        selected_proprio = proprio_raw[starts]
        mapped_object = object_raw[starts][:, OBJECT_PERMUTATION]
        teacher_state_raw[target] = np.concatenate(
            [selected_proprio, mapped_object], axis=1
        )
        states[target] = normalize(
            selected_proprio, student_norm["obs_min"], student_norm["obs_max"]
        )
        expert_raw = np.stack(
            [action_raw[int(start) : int(start) + HORIZON] for start in starts], axis=0
        )
        expert_chunks[target] = normalize(
            expert_raw, student_norm["action_min"], student_norm["action_max"]
        )
        numeric_demo_id = int(name.split("_")[-1])
        demo_id[target] = numeric_demo_id
        start_t[target] = starts
        is_train[target] = name in train_demos
        sample_demo_names.extend([name] * count)

        for local_index, start in enumerate(starts):
            channels = [
                resize_rgb(np.asarray(obs[key][int(start)]), IMAGE_SIZE)
                for key in CAMERA_KEYS
            ]
            images[cursor + local_index] = np.concatenate(channels, axis=0)
        cursor += count

    if cursor != sample_count:
        raise RuntimeError(f"loaded {cursor} samples, expected {sample_count}")
    for label, values in {
        "states": states,
        "expert_chunks": expert_chunks,
        "teacher_state_raw": teacher_state_raw,
    }.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{label} contains NaN/Inf")
    arrays = {
        "states": states,
        "images": images,
        "expert_chunks": expert_chunks,
        "demo_id": demo_id,
        "start_t": start_t,
        "is_train": is_train,
    }
    return arrays, teacher_state_raw, sample_demo_names


def range_stats(
    values: np.ndarray, minimum: np.ndarray, maximum: np.ndarray
) -> dict[str, Any]:
    finite = np.isfinite(values)
    below = finite & (values < minimum)
    above = finite & (values > maximum)
    outside = below | above
    sample_axes = tuple(range(1, values.ndim))
    outside_sample = outside.any(axis=sample_axes)
    nonfinite_sample = (~finite).any(axis=sample_axes)
    flattened = values.reshape(-1, values.shape[-1])
    flat_outside = outside.reshape(-1, values.shape[-1])
    return {
        "shape": list(values.shape),
        "finite": bool(finite.all()),
        "nonfinite_element_count": int((~finite).sum()),
        "nonfinite_sample_count": int(nonfinite_sample.sum()),
        "outside_element_count": int(outside.sum()),
        "outside_element_fraction": float(outside.mean()),
        "outside_sample_count": int(outside_sample.sum()),
        "outside_sample_fraction": float(outside_sample.mean()),
        "outside_count_per_last_dimension": flat_outside.sum(axis=0).tolist(),
        "min_per_last_dimension": np.nanmin(flattened, axis=0).astype(float).tolist(),
        "max_per_last_dimension": np.nanmax(flattened, axis=0).astype(float).tolist(),
    }


def infer_teacher(
    model,
    teacher_state_normalized: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    outputs = np.empty(
        (teacher_state_normalized.shape[0], HORIZON, ACTION_DIM), dtype=np.float32
    )
    for start in range(0, teacher_state_normalized.shape[0], batch_size):
        end = min(start + batch_size, teacher_state_normalized.shape[0])
        prediction, _ = model.predict_diffused(
            teacher_state_normalized[start:end], deterministic=True
        )
        prediction = np.asarray(prediction, dtype=np.float32)
        expected = (end - start, HORIZON * ACTION_DIM)
        if prediction.shape != expected:
            raise ValueError(
                f"teacher returned {prediction.shape} for batch {start}:{end}, "
                f"expected {expected}"
            )
        outputs[start:end] = prediction.reshape(-1, HORIZON, ACTION_DIM)
        print(f"TEACHER_BATCH={start}:{end}", flush=True)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path, default=DEFAULT_HDF5)
    parser.add_argument("--student-normalization", type=Path, default=DEFAULT_STUDENT_NORM)
    parser.add_argument("--split-report", type=Path, default=DEFAULT_SPLIT_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--demo-limit", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260920)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.demo_limit is not None and args.demo_limit <= 0:
        raise ValueError("--demo-limit must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    hdf5_artifact = artifact(args.hdf5)
    student_norm_artifact = artifact(args.student_normalization)
    split_report_artifact = artifact(args.split_report)
    student_norm = load_normalization(args.student_normalization, PROPRIO_DIM)
    train_demos, val_demos = load_demo_split(args.split_report)

    with h5py.File(args.hdf5, "r") as handle:
        if "data" not in handle:
            raise KeyError(f"{args.hdf5}: missing /data")
        selected = choose_samples(handle, args.max_samples, args.demo_limit)
        arrays, teacher_state_raw, sample_demo_names = load_samples(
            handle, selected, student_norm, train_demos, val_demos
        )
        hdf5_demo_names = set(sorted_demos(handle))
        if train_demos | val_demos != hdf5_demo_names:
            missing = sorted(hdf5_demo_names - (train_demos | val_demos))
            extra = sorted((train_demos | val_demos) - hdf5_demo_names)
            raise ValueError(
                f"preserved split does not partition HDF5 demos; missing={missing}, "
                f"extra={extra}"
            )
        env_args_raw = handle["data"].attrs.get("env_args", "")
        if isinstance(env_args_raw, bytes):
            env_args_raw = env_args_raw.decode("utf-8")
        try:
            env_args = json.loads(env_args_raw) if env_args_raw else None
        except json.JSONDecodeError:
            env_args = {"unparsed": str(env_args_raw)}

    (
        model,
        model_path,
        base_path,
        teacher_norm_path,
        preflight,
        teacher_state,
    ) = load_teacher(args.device)
    teacher_norm = load_normalization(teacher_norm_path, TEACHER_OBS_DIM)
    teacher_state_normalized = normalize(
        teacher_state_raw, teacher_norm["obs_min"], teacher_norm["obs_max"]
    )
    teacher_input_finite = np.isfinite(teacher_state_normalized).all(axis=1)
    teacher_input_in_range = (
        (teacher_state_normalized >= -1.0) & (teacher_state_normalized <= 1.0)
    ).all(axis=1)

    teacher_action_old = infer_teacher(
        model, teacher_state_normalized, args.batch_size
    )
    teacher_action_finite = np.isfinite(teacher_action_old).all(axis=(1, 2))
    teacher_action_raw = unnormalize_action(
        teacher_action_old,
        teacher_norm["action_min"],
        teacher_norm["action_max"],
    )
    teacher_action_student_unclipped = normalize(
        teacher_action_raw,
        student_norm["action_min"],
        student_norm["action_max"],
    )
    teacher_student_finite = np.isfinite(teacher_action_student_unclipped).all(
        axis=(1, 2)
    )
    teacher_student_in_range = (
        (teacher_action_student_unclipped >= -1.0)
        & (teacher_action_student_unclipped <= 1.0)
    ).all(axis=(1, 2))
    teacher_valid = (
        teacher_input_finite
        & teacher_input_in_range
        & teacher_action_finite
        & teacher_student_finite
        & teacher_student_in_range
    )
    teacher_chunks = np.clip(
        np.nan_to_num(
            teacher_action_student_unclipped,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ),
        -1.0,
        1.0,
    ).astype(np.float32)

    arrays["teacher_chunks"] = teacher_chunks
    arrays["teacher_valid"] = teacher_valid.astype(np.bool_)
    expected_shapes = {
        "states": (len(teacher_valid), PROPRIO_DIM),
        "images": (len(teacher_valid), 6, IMAGE_SIZE, IMAGE_SIZE),
        "expert_chunks": (len(teacher_valid), HORIZON, ACTION_DIM),
        "teacher_chunks": (len(teacher_valid), HORIZON, ACTION_DIM),
        "demo_id": (len(teacher_valid),),
        "start_t": (len(teacher_valid),),
        "teacher_valid": (len(teacher_valid),),
        "is_train": (len(teacher_valid),),
    }
    for key, shape in expected_shapes.items():
        if arrays[key].shape != shape:
            raise ValueError(f"{key} shape={arrays[key].shape}, expected={shape}")

    args.output = args.output.resolve()
    save_npz_atomic(args.output, arrays)
    output_artifact = artifact(args.output)
    manifest_path = args.output.with_suffix(".manifest.json")
    script_path = Path(__file__).resolve()

    clip_mask = np.abs(teacher_action_student_unclipped - teacher_chunks) > 1e-7
    clip_sample_mask = clip_mask.any(axis=(1, 2))
    stats = {
        "teacher_state_raw_against_teacher_normalization": range_stats(
            teacher_state_raw, teacher_norm["obs_min"], teacher_norm["obs_max"]
        ),
        "teacher_state_normalized": range_stats(
            teacher_state_normalized,
            np.asarray(-1.0, dtype=np.float32),
            np.asarray(1.0, dtype=np.float32),
        ),
        "student_state_normalized": range_stats(
            arrays["states"],
            np.asarray(-1.0, dtype=np.float32),
            np.asarray(1.0, dtype=np.float32),
        ),
        "expert_action_student_normalized": range_stats(
            arrays["expert_chunks"],
            np.asarray(-1.0, dtype=np.float32),
            np.asarray(1.0, dtype=np.float32),
        ),
        "teacher_action_teacher_normalized": range_stats(
            teacher_action_old,
            np.asarray(-1.0, dtype=np.float32),
            np.asarray(1.0, dtype=np.float32),
        ),
        "teacher_action_raw": range_stats(
            teacher_action_raw,
            teacher_norm["action_min"],
            teacher_norm["action_max"],
        ),
        "teacher_action_student_normalized_before_clip": range_stats(
            teacher_action_student_unclipped,
            np.asarray(-1.0, dtype=np.float32),
            np.asarray(1.0, dtype=np.float32),
        ),
        "teacher_action_student_normalized_after_clip": range_stats(
            teacher_chunks,
            np.asarray(-1.0, dtype=np.float32),
            np.asarray(1.0, dtype=np.float32),
        ),
        "teacher_action_clip": {
            "element_count": int(clip_mask.sum()),
            "element_fraction": float(clip_mask.mean()),
            "sample_count": int(clip_sample_mask.sum()),
            "sample_fraction": float(clip_sample_mask.mean()),
            "count_per_action_dimension": clip_mask.reshape(-1, ACTION_DIM)
            .sum(axis=0)
            .tolist(),
        },
        "teacher_valid": {
            "valid_count": int(teacher_valid.sum()),
            "invalid_count": int((~teacher_valid).sum()),
            "valid_fraction": float(teacher_valid.mean()),
            "invalid_teacher_input_nonfinite": int((~teacher_input_finite).sum()),
            "invalid_teacher_input_out_of_range": int(
                (teacher_input_finite & ~teacher_input_in_range).sum()
            ),
            "invalid_teacher_action_nonfinite": int((~teacher_action_finite).sum()),
            "invalid_student_action_nonfinite": int((~teacher_student_finite).sum()),
            "invalid_student_action_out_of_range": int(
                (teacher_student_finite & ~teacher_student_in_range).sum()
            ),
        },
    }

    manifest = {
        "status": "pass",
        "created_utc": utc_now(),
        "purpose": "privileged_low_dimensional_dsrl_na_to_dual_rgb_distillation",
        "teacher_label_semantics": (
            "final normalized physical action chunk returned by predict_diffused; "
            "not the DSRL actor latent noise"
        ),
        "deterministic_teacher": True,
        "source_environment": env_args,
        "sample_selection": {
            "max_samples": args.max_samples,
            "demo_limit": args.demo_limit,
            "sample_count": int(len(teacher_valid)),
            "demo_count": int(len(set(sample_demo_names))),
            "demo_names": list(dict.fromkeys(sample_demo_names)),
            "train_sample_count": int(arrays["is_train"].sum()),
            "val_sample_count": int((~arrays["is_train"]).sum()),
            "train_demo_count_in_output": int(
                len(set(sample_demo_names) & train_demos)
            ),
            "val_demo_count_in_output": int(len(set(sample_demo_names) & val_demos)),
            "horizon": HORIZON,
            "rule": "all start_t satisfying start_t + 4 <= demo_length, then CLI limits",
            "formal_training_filter": "is_train == True",
        },
        "schema": {
            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for key, value in arrays.items()
        },
        "student_input_contract": {
            "state": "student-normalized 9D proprioception at start_t",
            "rgb": (
                "uint8 CHW channels 0:3 agentview RGB, 3:6 robot0_eye_in_hand RGB"
            ),
            "object_state_used_by_student": False,
        },
        "mapping": {
            "hdf5_proprio_keys": list(PROPRIO_KEYS),
            "hdf5_camera_keys": list(CAMERA_KEYS),
            "hdf5_object_order": [
                "relative_position_3",
                "relative_quaternion_4",
                "object_position_3",
                "object_quaternion_4",
            ],
            "teacher_object_order": [
                "object_position_3",
                "object_quaternion_4",
                "relative_position_3",
                "relative_quaternion_4",
            ],
            "object_permutation_zero_based": OBJECT_PERMUTATION.tolist(),
            "full_23d_permutation_zero_based": FULL_STATE_PERMUTATION.tolist(),
        },
        "normalization_pipeline": [
            "raw current HDF5 state",
            "object permutation into teacher 23D order",
            "teacher observation min-max normalization",
            "frozen final DSRL-NA predict_diffused",
            "teacher action min-max unnormalization to raw action",
            "student action min-max normalization",
            "clip teacher target to [-1, 1] with clip statistics recorded",
        ],
        "normalization": {
            "teacher": normalization_manifest(teacher_norm),
            "student": normalization_manifest(student_norm),
        },
        "statistics": stats,
        "artifacts": {
            "source_hdf5": hdf5_artifact,
            "teacher_dsrl_model": artifact(model_path),
            "teacher_base_dp": artifact(base_path),
            "teacher_normalization": artifact(teacher_norm_path),
            "student_normalization": student_norm_artifact,
            "preserved_train_val_split": split_report_artifact,
            "generator": artifact(script_path),
            "output_npz": output_artifact,
        },
        "teacher_run": {
            "sb3_timesteps": teacher_state.get("sb3_timesteps"),
            "model_sha256": teacher_state["model"]["sha256"],
            "preflight_created_utc": preflight.get("created_utc"),
        },
        "seed": args.seed,
        "device": args.device,
        "batch_size": args.batch_size,
    }
    write_json_atomic(manifest_path, manifest)
    print(f"DISTILL_LABEL_NPZ={args.output}", flush=True)
    print(f"DISTILL_LABEL_MANIFEST={manifest_path}", flush=True)
    print(f"DISTILL_LABEL_SAMPLES={len(teacher_valid)}", flush=True)
    print(
        f"DISTILL_LABEL_VALID={int(teacher_valid.sum())}/{len(teacher_valid)}",
        flush=True,
    )
    print(
        f"DISTILL_LABEL_CLIPPED_SAMPLES={int(clip_sample_mask.sum())}/"
        f"{len(teacher_valid)}",
        flush=True,
    )
    print(f"DISTILL_LABEL_SHA256={output_artifact['sha256']}", flush=True)
    print("DISTILL_LABEL_COMPLETE=True", flush=True)


if __name__ == "__main__":
    main()

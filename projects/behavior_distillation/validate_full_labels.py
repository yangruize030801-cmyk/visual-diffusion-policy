#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np


ROOT = Path("/home/yrz/dual_rgb_dp_distill")
NPZ_PATH = ROOT / "data/can_dual_rgb_dsrl_teacher_full.npz"
MANIFEST_PATH = ROOT / "data/can_dual_rgb_dsrl_teacher_full.manifest.json"
AUDIT_PATH = ROOT / "logs/full_contract_audit.json"
HDF5_PATH = Path("/home/yrz/dual_rgb_dp_clean/data/image_agentview_eyeinhand.hdf5")
NORM_PATH = Path(
    "/home/yrz/dual_rgb_dp_clean/data/robomimic/can-dual-rgb/normalization.npz"
)
SPLIT_PATH = Path(
    "/home/yrz/dual_rgb_dp_clean/data/robomimic/can-dual-rgb/conversion_report.json"
)
PROPRIO_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
CAMERA_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
HORIZON = 4


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(values: np.ndarray, minimum: np.ndarray, maximum: np.ndarray) -> np.ndarray:
    return (
        2.0 * (values - minimum) / (maximum - minimum + 1e-6) - 1.0
    ).astype(np.float32)


def resize_rgb(image: np.ndarray) -> np.ndarray:
    if image.shape[:2] != (96, 96):
        image = cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA)
    return np.transpose(image, (2, 0, 1)).astype(np.uint8, copy=False)


manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
train_names = set(split["train_demos"])
val_names = set(split["val_demos"])
assert len(train_names) == 180, len(train_names)
assert len(val_names) == 20, len(val_names)
assert not train_names & val_names

npz_sha256 = sha256_file(NPZ_PATH)
assert npz_sha256 == manifest["artifacts"]["output_npz"]["sha256"]
assert NPZ_PATH.stat().st_size == manifest["artifacts"]["output_npz"]["bytes"]

with np.load(NPZ_PATH, allow_pickle=False) as dataset:
    expected_keys = {
        "states",
        "images",
        "expert_chunks",
        "teacher_chunks",
        "demo_id",
        "start_t",
        "teacher_valid",
        "is_train",
    }
    assert set(dataset.files) == expected_keys, dataset.files
    states = dataset["states"]
    images = dataset["images"]
    expert_chunks = dataset["expert_chunks"]
    teacher_chunks = dataset["teacher_chunks"]
    demo_id = dataset["demo_id"]
    start_t = dataset["start_t"]
    teacher_valid = dataset["teacher_valid"]
    is_train = dataset["is_train"]

assert states.shape == (22607, 9) and states.dtype == np.float32
assert images.shape == (22607, 6, 96, 96) and images.dtype == np.uint8
assert expert_chunks.shape == (22607, 4, 7) and expert_chunks.dtype == np.float32
assert teacher_chunks.shape == (22607, 4, 7) and teacher_chunks.dtype == np.float32
assert demo_id.shape == (22607,) and demo_id.dtype == np.int32
assert start_t.shape == (22607,) and start_t.dtype == np.int32
assert teacher_valid.shape == (22607,) and teacher_valid.dtype == np.bool_
assert is_train.shape == (22607,) and is_train.dtype == np.bool_
assert np.isfinite(states).all()
assert np.isfinite(expert_chunks).all()
assert np.isfinite(teacher_chunks).all()
assert (teacher_chunks >= -1.0).all() and (teacher_chunks <= 1.0).all()
assert int(teacher_valid.sum()) == 22314

with np.load(NORM_PATH, allow_pickle=False) as normalization:
    obs_min = np.asarray(normalization["obs_min"], dtype=np.float32)
    obs_max = np.asarray(normalization["obs_max"], dtype=np.float32)
    action_min = np.asarray(normalization["action_min"], dtype=np.float32)
    action_max = np.asarray(normalization["action_max"], dtype=np.float32)

alignment_indices: list[int] = []
expected_train_samples = 0
expected_val_samples = 0
with h5py.File(HDF5_PATH, "r") as handle:
    all_names = sorted(
        handle["data"].keys(), key=lambda name: int(name.split("_")[-1])
    )
    assert set(all_names) == train_names | val_names
    for name in all_names:
        numeric_id = int(name.split("_")[-1])
        positions = np.flatnonzero(demo_id == numeric_id)
        demo_length = int(handle["data"][name]["actions"].shape[0])
        expected_count = demo_length - HORIZON + 1
        assert len(positions) == expected_count, (name, len(positions), expected_count)
        assert np.array_equal(start_t[positions], np.arange(expected_count, dtype=np.int32))
        expected_split = name in train_names
        assert np.all(is_train[positions] == expected_split), name
        if expected_split:
            expected_train_samples += expected_count
        else:
            expected_val_samples += expected_count
        alignment_indices.extend([int(positions[0]), int(positions[-1])])

    for index in alignment_indices:
        name = f"demo_{int(demo_id[index])}"
        timestep = int(start_t[index])
        demo = handle["data"][name]
        obs = demo["obs"]
        proprio_raw = np.concatenate(
            [np.asarray(obs[key][timestep], dtype=np.float32) for key in PROPRIO_KEYS]
        )
        expected_state = normalize(proprio_raw, obs_min, obs_max)
        assert np.allclose(states[index], expected_state, atol=1e-6), (name, timestep)
        action_raw = np.asarray(
            demo["actions"][timestep : timestep + HORIZON], dtype=np.float32
        )
        expected_expert = normalize(action_raw, action_min, action_max)
        assert np.allclose(expert_chunks[index], expected_expert, atol=1e-6), (
            name,
            timestep,
        )
        expected_image = np.concatenate(
            [resize_rgb(np.asarray(obs[key][timestep])) for key in CAMERA_KEYS], axis=0
        )
        assert np.array_equal(images[index], expected_image), (name, timestep)

assert expected_train_samples == 20361, expected_train_samples
assert expected_val_samples == 2246, expected_val_samples
assert int(is_train.sum()) == expected_train_samples
assert int((~is_train).sum()) == expected_val_samples
assert len(np.unique(demo_id[is_train])) == 180
assert len(np.unique(demo_id[~is_train])) == 20

manifest_selection = manifest["sample_selection"]
assert manifest_selection["train_sample_count"] == expected_train_samples
assert manifest_selection["val_sample_count"] == expected_val_samples
assert manifest_selection["formal_training_filter"] == "is_train == True"
manifest_valid = manifest["statistics"]["teacher_valid"]
assert manifest_valid["valid_count"] == int(teacher_valid.sum())
assert manifest_valid["invalid_count"] == int((~teacher_valid).sum())
assert manifest_valid["invalid_student_action_out_of_range"] == 106

train_valid = int((teacher_valid & is_train).sum())
val_valid = int((teacher_valid & ~is_train).sum())
sample_pixels = images[np.linspace(0, len(images) - 1, 64, dtype=np.int64)]
assert float(sample_pixels.std()) > 1.0

audit = {
    "status": "pass",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "npz": {
        "path": str(NPZ_PATH),
        "bytes": int(NPZ_PATH.stat().st_size),
        "sha256": npz_sha256,
    },
    "manifest": {
        "path": str(MANIFEST_PATH),
        "bytes": int(MANIFEST_PATH.stat().st_size),
        "sha256": sha256_file(MANIFEST_PATH),
    },
    "samples": {
        "total": int(len(states)),
        "train": int(expected_train_samples),
        "val": int(expected_val_samples),
        "teacher_valid_total": int(teacher_valid.sum()),
        "teacher_invalid_total": int((~teacher_valid).sum()),
        "teacher_valid_train": train_valid,
        "teacher_invalid_train": int(expected_train_samples - train_valid),
        "teacher_valid_val": val_valid,
        "teacher_invalid_val": int(expected_val_samples - val_valid),
    },
    "demos": {"train": 180, "val": 20, "total": 200},
    "alignment": {
        "samples_checked": len(alignment_indices),
        "rule": "first and last valid start_t from every one of 200 demos",
        "states_match_hdf5_and_student_normalization": True,
        "expert_chunks_match_hdf5_and_student_normalization": True,
        "images_match_hdf5_resize_and_channel_order": True,
        "all_start_t_sequences_complete_and_contiguous": True,
    },
    "numeric": {
        "states_all_finite": True,
        "expert_chunks_all_finite": True,
        "teacher_chunks_all_finite": True,
        "teacher_chunks_within_minus1_plus1": True,
        "sampled_image_std": float(sample_pixels.std()),
    },
}
AUDIT_PATH.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(audit, indent=2, sort_keys=True))

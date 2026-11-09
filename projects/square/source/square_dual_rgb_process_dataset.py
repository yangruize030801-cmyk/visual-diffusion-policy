#!/usr/bin/env python3
"""Convert the verified robomimic Square HDF5 into DPPO's stitched NPZ format.

The DPPO model consumes one RGB tensor.  For this baseline the two cameras are
stored as six channels in a fixed order: agentview RGB, then eye-in-hand RGB.
Object observations are intentionally excluded from the state vector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import h5py
import numpy as np
import cv2


CAMERA_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode_attr(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def sorted_demos(handle: h5py.File) -> list[str]:
    names = list(handle["data"].keys())
    return sorted(names, key=lambda name: int(name.split("_")[-1]))


def read_demo(handle: h5py.File, name: str, image_size: int):
    demo = handle["data"][name]
    obs = demo["obs"]
    actions = np.asarray(demo["actions"], dtype=np.float32)
    state = np.concatenate(
        [np.asarray(obs[key], dtype=np.float32) for key in STATE_KEYS], axis=1
    )
    camera_arrays = []
    for key in CAMERA_KEYS:
        image = np.asarray(obs[key])
        if image.ndim != 4 or image.shape[-1] != 3:
            raise ValueError(f"{name}/{key} has invalid shape {image.shape}")
        camera = np.transpose(image, (0, 3, 1, 2))
        if camera.shape[-2:] != (image_size, image_size):
            resized = np.empty(
                (camera.shape[0], 3, image_size, image_size), dtype=np.uint8
            )
            for frame_index in range(camera.shape[0]):
                resized[frame_index] = np.transpose(
                    cv2.resize(
                        np.transpose(camera[frame_index], (1, 2, 0)),
                        (image_size, image_size),
                        interpolation=cv2.INTER_AREA,
                    ),
                    (2, 0, 1),
                )
            camera = resized
        camera_arrays.append(camera)
    images = np.concatenate(camera_arrays, axis=1).astype(np.uint8, copy=False)
    if state.shape[0] != actions.shape[0] or images.shape[0] != actions.shape[0]:
        raise ValueError(
            f"{name}: state={state.shape}, images={images.shape}, actions={actions.shape}"
        )
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(f"{name}: expected actions [T,7], got {actions.shape}")
    return state, actions, images


def normalize(values: np.ndarray, minimum: np.ndarray, maximum: np.ndarray) -> np.ndarray:
    return (2.0 * (values - minimum) / (maximum - minimum + 1e-6) - 1.0).astype(
        np.float32
    )


def save_split(path: Path, states, actions, images, lengths, rewards):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        states=states,
        actions=actions,
        images=images,
        rewards=rewards,
        terminals=np.zeros((states.shape[0],), dtype=np.bool_),
        traj_lengths=np.asarray(lengths, dtype=np.int64),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-path", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=96)
    args = parser.parse_args()
    if not 0 <= args.val_split < 1:
        raise ValueError("val-split must be in [0, 1)")

    source_sha256 = sha256_file(args.load_path)
    with h5py.File(args.load_path, "r") as handle:
        if "data" not in handle:
            raise KeyError("missing /data")
        env_args = decode_attr(handle["data"].attrs.get("env_args"))
        if isinstance(env_args, str):
            env_args = json.loads(env_args)
        env_name = str((env_args or {}).get("env_name", ""))
        if env_name != "NutAssemblySquare":
            raise ValueError(f"unexpected env_name={env_name!r}")

        demos = sorted_demos(handle)
        if not demos:
            raise ValueError("dataset has no demos")
        rng = random.Random(args.seed)
        shuffled = list(range(len(demos)))
        rng.shuffle(shuffled)
        num_val = int(round(len(demos) * args.val_split))
        val_indices = set(shuffled[:num_val])
        train_names = [name for i, name in enumerate(demos) if i not in val_indices]
        val_names = [name for i, name in enumerate(demos) if i in val_indices]

        all_data = {}
        for name in demos:
            state, action, image = read_demo(handle, name, args.image_size)
            all_data[name] = (state, action, image)

        train_states = np.concatenate([all_data[n][0] for n in train_names], axis=0)
        train_actions = np.concatenate([all_data[n][1] for n in train_names], axis=0)
        obs_min, obs_max = train_states.min(axis=0), train_states.max(axis=0)
        action_min, action_max = train_actions.min(axis=0), train_actions.max(axis=0)

        def make_arrays(names):
            states = np.concatenate(
                [normalize(all_data[n][0], obs_min, obs_max) for n in names], axis=0
            )
            actions = np.concatenate(
                [normalize(all_data[n][1], action_min, action_max) for n in names], axis=0
            )
            images = np.concatenate([all_data[n][2] for n in names], axis=0)
            lengths = [all_data[n][1].shape[0] for n in names]
            rewards = np.zeros((states.shape[0],), dtype=np.float32)
            return states, actions, images, lengths, rewards

        train = make_arrays(train_names)
        val = make_arrays(val_names) if val_names else None

    args.save_dir.mkdir(parents=True, exist_ok=True)
    save_split(args.save_dir / "train.npz", *train)
    if val is not None:
        save_split(args.save_dir / "val.npz", *val)
    np.savez_compressed(
        args.save_dir / "normalization.npz",
        obs_min=obs_min,
        obs_max=obs_max,
        action_min=action_min,
        action_max=action_max,
    )
    report = {
        "source": str(args.load_path.resolve()),
        "source_sha256": source_sha256,
        "env_name": env_name,
        "seed": args.seed,
        "val_split": args.val_split,
        "camera_keys": list(CAMERA_KEYS),
        "image_size": args.image_size,
        "state_keys": list(STATE_KEYS),
        "object_state_excluded": True,
        "train_demos": train_names,
        "val_demos": val_names,
        "train": {
            "states_shape": list(train[0].shape),
            "actions_shape": list(train[1].shape),
            "images_shape": list(train[2].shape),
            "traj_lengths": train[3],
        },
        "val": None
        if val is None
        else {
            "states_shape": list(val[0].shape),
            "actions_shape": list(val[1].shape),
            "images_shape": list(val[2].shape),
            "traj_lengths": val[3],
        },
    }
    (args.save_dir / "conversion_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print("DUAL_RGB_CONVERSION_OK")


if __name__ == "__main__":
    main()

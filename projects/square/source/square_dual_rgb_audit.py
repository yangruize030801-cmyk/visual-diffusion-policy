#!/usr/bin/env python3
"""Audit the raw dual-RGB Square dataset before any training starts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py


REQUIRED_OBS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
)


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    if not dataset.is_file():
        raise FileNotFoundError(dataset)

    report = {
        "dataset": str(dataset),
        "file_size": dataset.stat().st_size,
        "sha256": sha256_file(dataset),
        "required_observations": list(REQUIRED_OBS),
    }

    with h5py.File(dataset, "r") as handle:
        if "data" not in handle:
            raise KeyError("missing /data")
        demos = sorted(handle["data"].keys())
        if not demos:
            raise ValueError("dataset has no demos")

        env_args = decode_attr(handle["data"].attrs.get("env_args"))
        if env_args is None:
            raise KeyError("missing /data env_args")
        if isinstance(env_args, str):
            env_args = json.loads(env_args)
        env_name = str(env_args.get("env_name", ""))
        if env_name != "NutAssemblySquare":
            raise ValueError(f"unexpected env_name={env_name!r}")

        demo_reports = []
        for demo_name in demos:
            demo = handle["data"][demo_name]
            if "obs" not in demo or "actions" not in demo:
                raise KeyError(f"{demo_name} missing obs/actions")
            actions = demo["actions"]
            if len(actions.shape) != 2 or actions.shape[1] != 7:
                raise ValueError(
                    f"{demo_name} actions shape={actions.shape}, expected [T,7]"
                )
            obs = demo["obs"]
            missing = [key for key in REQUIRED_OBS if key not in obs]
            if missing:
                raise KeyError(f"{demo_name} missing observations={missing}")

            obs_shapes = {}
            for key in REQUIRED_OBS:
                shape = tuple(int(x) for x in obs[key].shape)
                if shape[0] != actions.shape[0]:
                    raise ValueError(
                        f"{demo_name}/{key} length={shape[0]} != actions={actions.shape[0]}"
                    )
                obs_shapes[key] = list(shape)

            image_shapes = {
                key: obs_shapes[key]
                for key in ("agentview_image", "robot0_eye_in_hand_image")
            }
            for key, shape in image_shapes.items():
                if len(shape) != 4 or shape[-1] != 3:
                    raise ValueError(
                        f"{demo_name}/{key} shape={shape}, expected [T,H,W,3]"
                    )

            demo_reports.append(
                {
                    "name": demo_name,
                    "num_samples": int(actions.shape[0]),
                    "actions_shape": list(actions.shape),
                    "observation_shapes": obs_shapes,
                }
            )

        report.update(
            {
                "env_name": env_name,
                "num_demos": len(demos),
                "object_present_in_dataset": "object" in handle["data"][demos[0]]["obs"],
                "demos": demo_reports,
            }
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("DATASET_AUDIT_OK")


if __name__ == "__main__":
    main()

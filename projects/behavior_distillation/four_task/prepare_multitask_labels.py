"""Generate audited expert/privileged-teacher chunks for visual students."""

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import h5py
import numpy as np
from omegaconf import OmegaConf
import torch


SPECS = {
    "square": {
        "repo": "/home/yrz/LiftSquareQueue/src/dsrl_official_pristine",
        "hdf5": "/home/yrz/square_visual_dp_dsrl/data/image/square_dual_rgb_ph_v141.hdf5",
        "split": "/home/yrz/square_visual_dp_dsrl/data/robomimic/square-dual-rgb/conversion_report.json",
        "student_norm": "/home/yrz/square_visual_dp_dsrl/data/robomimic/square-dual-rgb/normalization.npz",
        "teacher_norm": "/home/yrz/Square/artifacts/dppo/log/robomimic/square/normalization.npz",
        "teacher_base": "/home/yrz/Square/artifacts/dppo/log/robomimic-pretrain/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt",
        "teacher_state": "/home/yrz/Square/stage3_official_dsrl_na_square_seed1_formal_paper_1m/LATEST_STATE.json",
        "proprio": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
        "cameras": ["agentview_image", "robot0_eye_in_hand_image"],
        "obs_dim": 23, "action_dim": 7, "horizon": 4,
        "algorithm": "dsrl_na", "env_version": "1.4.1",
    },
    "lift": {
        "repo": "/home/yrz/LiftSquareQueue/src/dsrl_official_pristine",
        "hdf5": "/home/yrz/lift_transport_visual/lift/data/image/dual_rgb.hdf5",
        "split": "/home/yrz/lift_transport_visual/lift/data/processed/CONVERSION_COMPLETE.json",
        "student_norm": "/home/yrz/lift_transport_visual/lift/data/processed/normalization.npz",
        "teacher_norm": "/home/yrz/Lift/artifacts/dppo/log/robomimic/lift/normalization.npz",
        "teacher_base": "/home/yrz/Lift/artifacts/dppo/log/robomimic-pretrain/lift/lift_pre_diffusion_mlp_ta4_td20/2024-06-28_14-47-58/checkpoint/state_5000.pt",
        "teacher_state": "/home/yrz/Lift/stage3_official_dsrl_na_lift_seed1_formal_paper_1m/LATEST_STATE.json",
        "proprio": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
        "cameras": ["agentview_image", "robot0_eye_in_hand_image"],
        "obs_dim": 19, "action_dim": 7, "horizon": 4,
        "algorithm": "dsrl_na", "env_version": "1.4.1",
    },
    "transport": {
        "repo": "/home/yrz/Transport/work/src/dsrl_official_pristine",
        "hdf5": "/home/yrz/lift_transport_visual/transport/data/image/dual_rgb.hdf5",
        "split": "/home/yrz/lift_transport_visual/transport/data/processed/CONVERSION_COMPLETE.json",
        "student_norm": "/home/yrz/lift_transport_visual/transport/data/processed/normalization.npz",
        "teacher_norm": "/home/yrz/Transport/data/dsrl_official_reproduction/artifacts/dppo/log/robomimic/transport/normalization.npz",
        "teacher_base": "/home/yrz/Transport/data/dsrl_official_reproduction/artifacts/dppo/log/robomimic-pretrain/transport/transport_pre_diffusion_mlp_ta8_td100_ddim-100steps_size2048/2025-04-21_08-40-08_47/checkpoint/state_3000.pt",
        "teacher_state": "/home/yrz/Transport/data/dsrl_official_reproduction/stage3_official_dsrl_sac_transport_seed1_formal_paper_10m/LATEST_STATE.json",
        "teacher_preflight": "/home/yrz/Transport/data/dsrl_official_reproduction/transport/LATEST_PREFLIGHT.json",
        "proprio": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos"],
        "cameras": ["shouldercamera0_image", "shouldercamera1_image"],
        "obs_dim": 59, "action_dim": 14, "horizon": 8,
        "algorithm": "dsrl_sac", "env_version": "1.4.1",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def module_sha256(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def norm(path, obs_dim, action_dim):
    with np.load(path, allow_pickle=False) as data:
        result = {key: np.asarray(data[key], np.float32) for key in
                  ("obs_min", "obs_max", "action_min", "action_max")}
    expected = {"obs_min": obs_dim, "obs_max": obs_dim,
                "action_min": action_dim, "action_max": action_dim}
    for key, length in expected.items():
        if result[key].shape != (length,) or not np.isfinite(result[key]).all():
            raise ValueError(f"{path}: invalid {key}: {result[key].shape}")
    return result


def scale(values, minimum, maximum):
    return (2 * (values - minimum) / (maximum - minimum + 1e-6) - 1).astype(np.float32)


def unscale(values, minimum, maximum):
    return ((values + 1) * 0.5 * (maximum - minimum) + minimum).astype(np.float32)


def load_teacher(task, spec, device):
    repo = Path(spec["repo"])
    sys.path[:0] = [str(repo / "stable-baselines3"), str(repo / "dppo"), str(repo)]
    from stable_baselines3 import DSRL, SAC
    from utils import load_base_policy

    class InferenceDSRL(DSRL):
        def __init__(self, *args, diffusion_act_dim=None, **kwargs):
            super().__init__(
                *args,
                diffusion_act_dim=diffusion_act_dim or (spec["horizon"], spec["action_dim"]),
                **kwargs,
            )

        def _get_torch_save_params(self):
            state_dicts, variables = super()._get_torch_save_params()
            state_dicts = list(state_dicts)
            if spec["algorithm"] == "dsrl_na" and "critic_noise.optimizer" not in state_dicts:
                state_dicts.append("critic_noise.optimizer")
            return state_dicts, variables

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("now", lambda pattern: datetime.now().strftime(pattern), replace=True)
    OmegaConf.register_new_resolver("round_up", math.ceil, replace=True)
    OmegaConf.register_new_resolver("round_down", math.floor, replace=True)
    cfg = OmegaConf.load(repo / "cfg" / "robomimic" / f"dsrl_{task}.yaml")
    cfg.base_policy_path = spec["teacher_base"]
    cfg.normalization_path = spec["teacher_norm"]
    cfg.dppo_path = str(repo / "dppo")
    cfg.device = cfg.model.device = device
    cfg.use_wandb = False
    OmegaConf.resolve(cfg)
    if (cfg.algorithm != spec["algorithm"] or int(cfg.obs_dim) != spec["obs_dim"]
            or int(cfg.act_steps) != spec["horizon"] or int(cfg.action_dim) != spec["action_dim"]):
        raise ValueError("Teacher configuration dimensions or algorithm mismatch")
    state = json.loads(Path(spec["teacher_state"]).read_text())
    if (state.get("status") != "pass" or state.get("algorithm") != spec["algorithm"]
            or not state.get("formal_training_complete") or not state.get("evaluation_complete")):
        raise ValueError("Teacher run is not completed and audited")
    model_path = Path(state["model"]["path"])
    if sha256(model_path) != state["model"]["sha256"]:
        raise ValueError("Teacher checkpoint hash mismatch")
    if "teacher_preflight" in spec:
        preflight = json.loads(Path(spec["teacher_preflight"]).read_text())
        if preflight.get("algorithm") != spec["algorithm"] or preflight.get("status") != "pass":
            raise ValueError("Transport teacher preflight is not passing")
        for key, path in (("base_policy", spec["teacher_base"]),
                          ("normalization", spec["teacher_norm"])):
            if preflight["artifacts"][key]["sha256"] != sha256(path):
                raise ValueError(f"Transport {key} differs from official preflight")
    cfg.model.network_path = cfg.base_policy_path
    base = load_base_policy(cfg)
    if spec["algorithm"] == "dsrl_sac":
        model = SAC.load(model_path, device=device, force_reset=True)
        if module_sha256(model.actor) != state["actor_sha256_after_chunk"]:
            raise ValueError("Transport SAC actor weights differ from official training record")
        if (not np.allclose(model.action_space.low, -1)
                or not np.allclose(model.action_space.high, 1)):
            raise ValueError("Transport SAC latent action bounds differ from official run")
    else:
        model = InferenceDSRL.load(
            model_path, device=device, diffusion_policy=base, force_reset=True
        )
        if model.diffusion_policy is not base:
            raise ValueError("Teacher did not retain expected frozen diffusion policy")
        if (int(model.diffusion_act_chunk), int(model.diffusion_act_dim)) != (spec["horizon"], spec["action_dim"]):
            raise ValueError("Loaded teacher action chunk dimensions differ from configuration")
    model.policy.set_training_mode(False)
    if int(np.prod(model.action_space.shape)) != spec["horizon"] * spec["action_dim"]:
        raise ValueError("Teacher actor action space differs from diffusion action chunk")
    return model, model_path, base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=SPECS)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--samples-per-demo", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive")
    if args.samples_per_demo is not None and args.samples_per_demo <= 0:
        raise ValueError("--samples-per-demo must be positive")
    spec = SPECS[args.task]
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    student_dim = 18 if args.task == "transport" else 9
    student_norm = norm(spec["student_norm"], student_dim, spec["action_dim"])
    teacher_norm = norm(spec["teacher_norm"], spec["obs_dim"], spec["action_dim"])
    split = json.loads(Path(spec["split"]).read_text())
    train_names = split["splits"]["train"]["demos"] if "splits" in split else split["train_demos"]
    output = args.output_root / args.task / "data"
    output.mkdir(parents=True, exist_ok=True)
    target = output / "teacher_train.npz"
    if target.exists():
        raise FileExistsError(target)

    with h5py.File(spec["hdf5"], "r") as source:
        env_args = json.loads(source["data"].attrs["env_args"])
        if env_args["env_version"] != spec["env_version"]:
            raise ValueError("HDF5 environment version differs from teacher environment")
        demos = source["data"]
        selected = [(name, max(0, len(demos[name]["actions"]) - spec["horizon"] + 1))
                    for name in train_names]
        if args.samples_per_demo is not None:
            selected = [(name, min(length, args.samples_per_demo)) for name, length in selected]
        selected = [(name, count) for name, count in selected if count]
        count = sum(length for _, length in selected)
        if args.max_samples:
            count = min(count, args.max_samples)
        shape = (count, spec["horizon"], spec["action_dim"])
        states = np.empty((count, student_dim), np.float32)
        images = np.empty((count, 6, 96, 96), np.uint8)
        expert = np.empty(shape, np.float32)
        teacher_obs = np.empty((count, spec["obs_dim"]), np.float32)
        demo_id = np.empty(count, np.int32)
        start_t = np.empty(count, np.int32)
        cursor = 0
        processed_demos = 0
        for name, available in selected:
            if cursor >= count:
                break
            take = min(available, count - cursor)
            demo = demos[name]
            obs = demo["obs"]
            action_raw = np.asarray(demo["actions"], np.float32)
            proprio = np.concatenate([np.asarray(obs[key], np.float32)[:take]
                                      for key in spec["proprio"]], axis=1)
            obj = np.asarray(obs["object"], np.float32)[:take]
            if proprio.shape != (take, student_dim) or obj.shape != (take, spec["obs_dim"] - student_dim):
                raise ValueError(f"{name}: observation shape mismatch")
            target_slice = slice(cursor, cursor + take)
            teacher_obs[target_slice] = np.concatenate((proprio, obj), axis=1)
            states[target_slice] = scale(proprio, student_norm["obs_min"], student_norm["obs_max"])
            for index in range(take):
                raw = action_raw[index:index + spec["horizon"]]
                expert[cursor + index] = scale(raw, student_norm["action_min"], student_norm["action_max"])
                rgb = [np.asarray(obs[key][index]) for key in spec["cameras"]]
                rgb = [cv2.resize(x, (96, 96), interpolation=cv2.INTER_AREA)
                       if x.shape[:2] != (96, 96) else x for x in rgb]
                images[cursor + index] = np.concatenate([x.transpose(2, 0, 1) for x in rgb])
            demo_id[target_slice] = int(name.split("_")[-1])
            start_t[target_slice] = np.arange(take)
            cursor += take
            processed_demos += 1
            print(f"DEMO={name} SAMPLES={cursor}/{count}", flush=True)

    teacher_input = scale(teacher_obs, teacher_norm["obs_min"], teacher_norm["obs_max"])
    input_valid = np.isfinite(teacher_input).all(1) & (np.abs(teacher_input) <= 1).all(1)
    model, model_path, base = load_teacher(args.task, spec, args.device)
    old_actions = np.empty(shape, np.float32)
    for first in range(0, count, 128):
        last = min(first + 128, count)
        if spec["algorithm"] == "dsrl_sac":
            noise, _ = model.predict(teacher_input[first:last], deterministic=True)
            noise = np.asarray(noise, np.float32)
            if noise.shape != (last - first, spec["horizon"] * spec["action_dim"]):
                raise ValueError(f"Transport SAC noise shape mismatch at {first}:{last}")
            with torch.no_grad():
                actions = base(
                    torch.as_tensor(teacher_input[first:last], device=args.device),
                    torch.as_tensor(noise.reshape(-1, *shape[1:]), device=args.device),
                )
            actions = np.asarray(actions).reshape(last - first, -1)
        else:
            actions, _ = model.predict_diffused(teacher_input[first:last], deterministic=True)
        if np.asarray(actions).shape != (last - first, spec["horizon"] * spec["action_dim"]):
            raise ValueError(f"Teacher output shape mismatch at {first}:{last}")
        old_actions[first:last] = np.asarray(actions, np.float32).reshape(-1, *shape[1:])
        print(f"TEACHER_BATCH={first}:{last}/{count}", flush=True)
    raw_actions = unscale(old_actions, teacher_norm["action_min"], teacher_norm["action_max"])
    new_actions = scale(raw_actions, student_norm["action_min"], student_norm["action_max"])
    action_valid = np.isfinite(new_actions).all((1, 2)) & (np.abs(new_actions) <= 1).all((1, 2))
    valid = input_valid & action_valid
    if valid.mean() < 0.90:
        raise ValueError(f"Only {valid.mean():.2%} teacher labels valid; inspect mapping")
    arrays = dict(states=states, images=images, expert_chunks=expert,
                  teacher_chunks=np.clip(np.nan_to_num(new_actions), -1, 1),
                  teacher_valid=valid, is_train=np.ones(count, bool),
                  demo_id=demo_id, start_t=start_t)
    if not np.isfinite(states).all() or not np.isfinite(expert).all():
        raise ValueError("Nonfinite expert input or action")
    temporary = target.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(target)
    manifest = {
        "status": "complete", "task": args.task, "sample_count": count,
        "demo_count": processed_demos, "samples_per_demo_limit": args.samples_per_demo,
        "max_samples_limit": args.max_samples, "teacher_algorithm": spec["algorithm"],
        "teacher_label_semantics": "deterministic final normalized physical action chunk",
        "teacher_decoding": "SAC.predict noise then frozen DP once" if spec["algorithm"] == "dsrl_sac" else "DSRL-NA predict_diffused",
        "student_input": f"dual RGB 6x96x96 plus {student_dim}D proprioception; no object state",
        "object_mapping": "direct HDF5 object field from matching robomimic 1.4.1 environment",
        "action_shape": list(shape[1:]), "valid_teacher_count": int(valid.sum()),
        "valid_teacher_fraction": float(valid.mean()),
        "teacher_input_in_range_fraction": float(input_valid.mean()),
        "teacher_action_in_student_range_fraction": float(action_valid.mean()),
        "dataset": {"path": str(target), "sha256": sha256(target)},
        "teacher_checkpoint": {"path": str(model_path), "sha256": sha256(model_path)},
        "source": {key: {"path": spec[key], "sha256": sha256(spec[key])}
                   for key in ("hdf5", "split", "student_norm", "teacher_norm", "teacher_base")},
    }
    (output / "teacher_train.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: manifest[key] for key in ("status", "task", "sample_count", "valid_teacher_fraction")}), flush=True)


if __name__ == "__main__":
    main()

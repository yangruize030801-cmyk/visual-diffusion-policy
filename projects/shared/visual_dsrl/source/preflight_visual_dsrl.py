import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "dppo"))

from stable_baselines3 import DSRL
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from train_visual_dsrl import atomic_json, build_model, validate_contract
from utils import collect_rollouts
from visual_dsrl_env import EncodedVisualVecEnvWrapper, make_visual_robomimic_env
from visual_dsrl_policy import load_encoded_visual_policy


def assert_finite_model(model, label):
    bad = []
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            bad.append(name)
    if bad:
        raise FloatingPointError(f"{label} has non-finite parameters: {bad[:5]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "preflight_report.json"
    cfg = OmegaConf.load(args.config)
    cfg.run_dir = str(output_dir / "smoke_run")
    OmegaConf.resolve(cfg)
    report = {"state": "running", "started_unix": time.time(), "gates": {}}
    raw_env = None
    encoded_env = None

    try:
        report["gates"]["contract"] = validate_contract(cfg)
        torch.manual_seed(int(cfg.seed))
        np.random.seed(int(cfg.seed))

        raw_env = make_vec_env(
            lambda: make_visual_robomimic_env(cfg),
            n_envs=1,
            vec_env_cls=DummyVecEnv,
            seed=int(cfg.seed) + 101,
        )
        raw_obs = raw_env.reset()
        raw_shapes = {key: list(value.shape) for key, value in raw_obs.items()}
        expected_shapes = {
            "rgb": [1, int(cfg.cond_steps), 6, 96, 96],
            "state": [1, int(cfg.cond_steps), int(cfg.obs_dim)],
        }
        if raw_shapes != expected_shapes:
            raise RuntimeError(f"Raw observation shapes {raw_shapes} != {expected_shapes}")
        if "object" in raw_obs:
            raise RuntimeError("Privileged object state leaked into visual observation")
        report["gates"]["raw_env_reset"] = {
            "passed": True,
            "shapes": raw_shapes,
            "object_state_present": False,
        }

        encoded_policy = load_encoded_visual_policy(cfg)
        original_model_cfg = OmegaConf.create(
            OmegaConf.to_container(cfg.model, resolve=True)
        )
        original_model_cfg.network._target_ = (
            "model.diffusion.mlp_diffusion.VisionDiffusionMLP"
        )
        original_policy = hydra.utils.instantiate(original_model_cfg).eval()
        original_policy.requires_grad_(False)

        device = next(original_policy.parameters()).device
        raw_cond = {
            key: torch.as_tensor(value, device=device, dtype=torch.float32)
            for key, value in raw_obs.items()
        }
        generator = torch.Generator(device=device)
        generator.manual_seed(20260920)
        noise = torch.randn(
            (1, int(cfg.act_steps), int(cfg.action_dim)),
            generator=generator,
            device=device,
        )
        with torch.no_grad():
            reference = original_policy(
                cond={**raw_cond, "noise_action": noise.clone()}, deterministic=True
            ).trajectories
            encoded = encoded_policy.encode_observation(raw_obs, return_numpy=False)
            candidate = encoded_policy(encoded, noise.clone(), return_numpy=False)
        feature_shape = list(encoded.shape)
        if feature_shape != [1, int(cfg.encoded_dim)]:
            raise RuntimeError(f"Encoded feature shape is {feature_shape}")
        max_abs_diff = float(torch.max(torch.abs(reference - candidate)).item())
        if max_abs_diff != 0.0:
            raise RuntimeError(f"Raw-vs-encoded DP parity failed: {max_abs_diff}")
        report["gates"]["same_noise_action_parity"] = {
            "passed": True,
            "encoded_shape": feature_shape,
            "action_shape": list(candidate.shape),
            "max_abs_diff": max_abs_diff,
        }
        if any(parameter.requires_grad for parameter in encoded_policy.base_policy.parameters()):
            raise RuntimeError("Frozen visual DP still has trainable parameters")
        report["gates"]["frozen_visual_dp"] = {"passed": True}

        del original_policy, reference, candidate, raw_cond
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        encoded_env = EncodedVisualVecEnvWrapper(
            raw_env,
            encoded_policy,
            int(cfg.encoded_dim),
            int(cfg.act_steps),
            int(cfg.action_dim),
            float(cfg.train.action_magnitude),
        )
        raw_env = None
        obs = encoded_env.reset()
        noise_action = np.zeros(
            (1, int(cfg.act_steps), int(cfg.action_dim)), dtype=np.float32
        )
        action = encoded_policy(
            obs,
            torch.as_tensor(noise_action, device=encoded_policy.device),
        ).reshape(1, -1)
        next_obs, reward, done, infos = encoded_env.step(noise_action.reshape(1, -1))
        if next_obs.shape != (1, int(cfg.encoded_dim)):
            raise RuntimeError(f"Encoded env step shape is {next_obs.shape}")
        report["gates"]["encoded_env_step"] = {
            "passed": True,
            "observation_shape": list(next_obs.shape),
            "action_shape": list(action.shape),
            "reward": np.asarray(reward).tolist(),
            "done": np.asarray(done).tolist(),
        }

        smoke_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        smoke_cfg.run_dir = str(output_dir / "smoke_run")
        smoke_cfg.train.buffer_size = 256
        smoke_cfg.train.batch_size = 4
        smoke_cfg.train.learning_starts = 0
        smoke_cfg.train.utd = 1
        smoke_cfg.train.noise_critic_grad_steps = 1
        model = build_model(smoke_cfg, encoded_env, encoded_policy)
        from train_visual_dsrl import collect_visual_prefill

        collect_visual_prefill(model, encoded_env, 8, encoded_policy, smoke_cfg)
        sample = model.replay_buffer.sample(4)
        replay_shapes = {
            "observations": list(sample.observations.shape),
            "actions": list(sample.actions.shape),
            "next_observations": list(sample.next_observations.shape),
        }
        expected_replay = {
            "observations": [4, int(cfg.encoded_dim)],
            "actions": [4, int(cfg.act_steps) * int(cfg.action_dim)],
            "next_observations": [4, int(cfg.encoded_dim)],
        }
        if replay_shapes != expected_replay:
            raise RuntimeError(f"Replay shapes {replay_shapes} != {expected_replay}")
        report["gates"]["replay_contract"] = {
            "passed": True,
            "shapes": replay_shapes,
            "stores_rgb": False,
        }

        model.learn(total_timesteps=1)
        assert_finite_model(model.policy, "policy")
        assert_finite_model(model.critic_noise, "noise critic")
        losses = {}
        for key, value in model.logger.name_to_value.items():
            if key.startswith("train/") and isinstance(value, (int, float, np.number)):
                losses[key] = float(value)
        required_losses = {
            "train/actor_loss",
            "train/critic_loss",
            "train/noise_critic_loss",
        }
        if not required_losses.issubset(losses):
            raise RuntimeError(f"Missing smoke losses: {required_losses - set(losses)}")
        if not all(np.isfinite(value) for value in losses.values()):
            raise FloatingPointError(f"Non-finite smoke losses: {losses}")
        report["gates"]["one_dsrl_update"] = {
            "passed": True,
            "losses": losses,
        }

        checkpoint = output_dir / "smoke_dsrl_model"
        obs = encoded_env.reset()
        before, _ = model.predict_diffused(obs, deterministic=True)
        model.save(str(checkpoint))
        restored = DSRL.load(
            str(checkpoint),
            env=encoded_env,
            device=str(cfg.device),
        )
        # DSRL.load restores serialized scalar dimensions after construction;
        # replace only the frozen policy object and normalize the scalar types.
        restored.diffusion_policy = encoded_policy
        restored.diffusion_act_chunk = int(cfg.act_steps)
        restored.diffusion_act_dim = int(cfg.action_dim)
        after, _ = restored.predict_diffused(obs, deterministic=True)
        restore_diff = float(np.max(np.abs(before - after)))
        if restore_diff != 0.0:
            raise RuntimeError(f"Checkpoint restore parity failed: {restore_diff}")
        report["gates"]["checkpoint_restore"] = {
            "passed": True,
            "max_abs_diff": restore_diff,
            "checkpoint": str(checkpoint) + ".zip",
        }

        report["state"] = "passed"
        report["finished_unix"] = time.time()
        atomic_json(report_path, report)
        (output_dir / "PREFLIGHT_PASSED").touch()
        print("VISUAL_DSRL_PREFLIGHT_PASSED=True", flush=True)
        print(json.dumps(report["gates"], indent=2, sort_keys=True), flush=True)
    except Exception as exc:
        report.update(
            {
                "state": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "finished_unix": time.time(),
            }
        )
        atomic_json(report_path, report)
        (output_dir / "PREFLIGHT_FAILED").touch()
        raise
    finally:
        if encoded_env is not None:
            encoded_env.close()
        elif raw_env is not None:
            raw_env.close()


if __name__ == "__main__":
    main()

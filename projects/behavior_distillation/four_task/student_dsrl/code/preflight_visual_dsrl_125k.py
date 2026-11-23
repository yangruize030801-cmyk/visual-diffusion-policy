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
from train_visual_dsrl import atomic_json, build_model, collect_visual_prefill, validate_contract
from visual_dsrl_env import EncodedVisualVecEnvWrapper, make_visual_robomimic_env
from visual_dsrl_policy import load_encoded_visual_policy


def assert_finite_model(model, label):
    bad = [name for name, value in model.named_parameters() if not torch.isfinite(value).all()]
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
        if str(cfg.env.action_input_mode) != "physical":
            raise RuntimeError("Training environment must accept physical actions")
        if int(cfg.train.total_timesteps) != 125000:
            raise RuntimeError("Formal target must be exactly 125000 SB3 timesteps")
        if int(cfg.train.buffer_size) < int(cfg.train.total_timesteps) + int(cfg.train.init_rollout_steps):
            raise RuntimeError("Replay buffer is too small to retain the formal run")

        torch.manual_seed(int(cfg.seed))
        np.random.seed(int(cfg.seed))
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        report["gates"]["cuda"] = {
            "passed": True,
            "device": torch.cuda.get_device_name(0),
            "torch_cuda": torch.version.cuda,
        }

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
        if raw_shapes != expected_shapes or "object" in raw_obs:
            raise RuntimeError(f"Invalid visual observation contract: {raw_shapes}")
        report["gates"]["raw_observation"] = {
            "passed": True,
            "shapes": raw_shapes,
            "object_state_present": False,
        }

        visual_policy = load_encoded_visual_policy(cfg)
        original_model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        original_model_cfg.network._target_ = "model.diffusion.mlp_diffusion.VisionDiffusionMLP"
        original_policy = hydra.utils.instantiate(original_model_cfg).eval()
        original_policy.requires_grad_(False)
        device = next(original_policy.parameters()).device
        raw_cond = {
            key: torch.as_tensor(value, device=device, dtype=torch.float32)
            for key, value in raw_obs.items()
        }
        generator = torch.Generator(device=device)
        generator.manual_seed(20260921)
        noise = torch.randn(
            (1, int(cfg.act_steps), int(cfg.action_dim)),
            generator=generator,
            device=device,
        ).clamp(-float(cfg.train.action_magnitude), float(cfg.train.action_magnitude))
        with torch.no_grad():
            reference = original_policy(
                cond={**raw_cond, "noise_action": noise.clone()}, deterministic=True
            ).trajectories
            encoded = visual_policy.encode_observation(raw_obs, return_numpy=False)
            candidate = visual_policy(encoded, noise.clone(), return_numpy=False)
        max_abs_diff = float(torch.max(torch.abs(reference - candidate)).item())
        if list(encoded.shape) != [1, int(cfg.encoded_dim)] or max_abs_diff != 0.0:
            raise RuntimeError(f"Frozen DP parity failed: shape={list(encoded.shape)}, diff={max_abs_diff}")
        if any(value.requires_grad for value in visual_policy.base_policy.parameters()):
            raise RuntimeError("Frozen visual DP has trainable parameters")
        report["gates"]["frozen_dp_parity"] = {
            "passed": True,
            "encoded_shape": list(encoded.shape),
            "action_shape": list(candidate.shape),
            "max_abs_diff": max_abs_diff,
        }
        del original_policy, reference, candidate, raw_cond
        gc.collect()
        torch.cuda.empty_cache()

        encoded_env = EncodedVisualVecEnvWrapper(
            raw_env,
            visual_policy,
            cfg.encoded_dim,
            cfg.act_steps,
            cfg.action_dim,
            cfg.train.action_magnitude,
            action_input_mode=str(cfg.env.action_input_mode),
        )
        raw_env = None
        smoke_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        smoke_cfg.run_dir = str(output_dir / "smoke_run")
        smoke_cfg.train.buffer_size = 256
        smoke_cfg.train.batch_size = 4
        smoke_cfg.train.learning_starts = 0
        smoke_cfg.train.utd = 1
        smoke_cfg.train.noise_critic_grad_steps = 1
        model = build_model(smoke_cfg, encoded_env, visual_policy)
        collect_visual_prefill(model, encoded_env, 8, visual_policy, smoke_cfg)

        before_size = int(model.replay_buffer.size())
        before_decode_count = int(encoded_env.action_decode_count)
        model.learn(total_timesteps=1)
        after_size = int(model.replay_buffer.size())
        if after_size != before_size + 1:
            raise RuntimeError(f"Expected one new replay row, got {before_size} -> {after_size}")
        if int(encoded_env.action_decode_count) != before_decode_count:
            raise RuntimeError("Training wrapper decoded an already-physical action")
        replay_index = (model.replay_buffer.pos - 1) % model.replay_buffer.buffer_size
        replay_action = model.replay_buffer.actions[replay_index, 0]
        executed_action = encoded_env.last_forwarded_physical_actions[0]
        action_diff = float(np.max(np.abs(replay_action - executed_action)))
        if action_diff != 0.0:
            raise RuntimeError(f"Replay action differs from executed action: {action_diff}")
        report["gates"]["single_decode_action_routing"] = {
            "passed": True,
            "environment_input": "physical",
            "wrapper_decode_delta": 0,
            "replay_vs_executed_max_abs_diff": action_diff,
            "replay_action_shape": list(replay_action.shape),
        }

        assert_finite_model(model.policy, "policy")
        assert_finite_model(model.critic_noise, "noise critic")
        losses = {
            key: float(value)
            for key, value in model.logger.name_to_value.items()
            if key.startswith("train/") and isinstance(value, (int, float, np.number))
        }
        required = {"train/actor_loss", "train/critic_loss", "train/noise_critic_loss"}
        if not required.issubset(losses) or not all(np.isfinite(value) for value in losses.values()):
            raise RuntimeError(f"Invalid smoke losses: {losses}")
        report["gates"]["one_dsrl_update"] = {"passed": True, "losses": losses}


        # Check the serialized noise critic, optimizer and actor before a long run.
        model.policy.set_training_mode(False)
        obs_check=encoded_env.reset()
        expected_noise,_=model.predict(obs_check,deterministic=True)
        save_path=output_dir/'save_restore_model'
        model.save(str(save_path))
        loaded=DSRL.load(str(save_path)+'.zip',env=encoded_env,device=str(cfg.device),diffusion_act_dim=(int(cfg.act_steps),int(cfg.action_dim)))
        loaded.diffusion_policy=visual_policy
        loaded.policy.set_training_mode(False)
        restored_noise,_=loaded.predict(obs_check,deterministic=True)
        restore_diff=float(np.max(np.abs(expected_noise-restored_noise)))
        if restore_diff!=0.0:raise RuntimeError('restored actor differs')
        before=int(encoded_env.action_decode_count)
        physical=visual_policy(obs_check,restored_noise.reshape(1,int(cfg.act_steps),int(cfg.action_dim)),return_numpy=True).reshape(1,-1)
        encoded_env.step(physical)
        if encoded_env.action_decode_count!=before:raise RuntimeError('evaluation double decoded')
        if not np.array_equal(encoded_env.last_forwarded_physical_actions,physical):raise RuntimeError('evaluation forwarding differs')
        report['gates']['save_restore_and_evaluation_route']={'passed':True,'actor_noise_max_abs_diff':restore_diff,'wrapper_decode_delta':0,'physical_forwarding_verified':True}
        report["state"] = "passed"
        report["finished_unix"] = time.time()
        atomic_json(report_path, report)
        (output_dir / "PREFLIGHT_PASSED").touch()
        print("VISUAL_DSRL_125K_PREFLIGHT_PASSED=True", flush=True)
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

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "dppo"))

from stable_baselines3 import DSRL
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from utils import collect_rollouts
from visual_dsrl_env import EncodedVisualVecEnvWrapper, make_visual_robomimic_env
from visual_dsrl_policy import load_encoded_visual_policy


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp, path)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_contract(cfg):
    expected_encoded_dim = (
        int(cfg.model.network.spatial_emb) * int(cfg.model.network.num_img)
        + int(cfg.obs_dim) * int(cfg.cond_steps)
    )
    checks = {
        "algorithm_is_dsrl_na": cfg.algorithm == "dsrl_na",
        "object_state_excluded": "object" not in list(cfg.env.low_dim_keys),
        "dual_rgb": len(cfg.env.image_keys) == 2 and list(cfg.env.image_keys) == list(cfg.camera_keys),
        "action_chunk_matches_task": (int(cfg.act_steps), int(cfg.action_dim)) == ((4, 7) if cfg.task == "lift" else (8, 14)),
        "raw_state_matches_task": int(cfg.obs_dim) == (9 if cfg.task == "lift" else 18),
        "encoded_dim_matches": int(cfg.encoded_dim) == expected_encoded_dim,
        "ddim_protocol_matches_baseline": bool(cfg.model.use_ddim)
        and int(cfg.model.ddim_steps) == 5
        and int(cfg.model.denoising_steps) == 100,
        "augmentation_disabled_at_eval": not bool(cfg.model.network.augment),
        "controllable_full_noise": bool(cfg.model.controllable_noise),
        "checkpoint_exists": Path(cfg.base_policy_path).is_file(),
        "checkpoint_hash_matches": Path(cfg.base_policy_path).is_file()
        and file_sha256(cfg.base_policy_path) == str(cfg.base_policy_sha256),
        "normalization_exists": Path(cfg.normalization_path).is_file(),
        "env_metadata_exists": Path(cfg.robomimic_env_cfg_path).is_file(),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"Visual DSRL contract failed: {failed}")
    return checks


def make_encoded_env(cfg, visual_policy, n_envs):
    vec_cls = DummyVecEnv if int(n_envs) == 1 else SubprocVecEnv
    raw_env = make_vec_env(
        lambda: make_visual_robomimic_env(cfg),
        n_envs=int(n_envs),
        vec_env_cls=vec_cls,
        seed=int(cfg.seed) + 1,
    )
    return EncodedVisualVecEnvWrapper(
        raw_env,
        visual_policy,
        cfg.encoded_dim,
        cfg.act_steps,
        cfg.action_dim,
        cfg.train.action_magnitude,
    )


def collect_visual_prefill(model, env, num_steps, base_policy, cfg):
    """Fill DSRL-NA replay with physical DP actions, while env exposes noise actions."""
    obs = env.reset()
    for _ in range(int(num_steps)):
        noise = torch.randn(
            int(cfg.env.n_envs), int(cfg.act_steps), int(cfg.action_dim),
            device=cfg.device,
        ).clamp(-float(cfg.train.action_magnitude), float(cfg.train.action_magnitude))
        physical_action = base_policy(
            torch.as_tensor(obs, device=cfg.device, dtype=torch.float32),
            noise,
            return_numpy=False,
        )
        next_obs, reward, done, info = env.step_physical(
            physical_action.detach().cpu().numpy().reshape(
                int(cfg.env.n_envs), -1
            )
        )
        model.replay_buffer.add(
            obs=obs,
            next_obs=next_obs,
            action=physical_action.detach().cpu().numpy().reshape(
                int(cfg.env.n_envs), -1
            ),
            reward=reward,
            done=done,
            infos=info,
        )
        obs = next_obs
    model.replay_buffer.final_offline_step()


class RunStatusCallback(BaseCallback):
    def __init__(self, run_dir, every=25):
        super().__init__(verbose=0)
        self.run_dir = Path(run_dir)
        self.every = int(every)
        self.started = time.time()

    def _on_step(self):
        if self.n_calls == 1 or self.n_calls % self.every == 0:
            values = {}
            for key, value in self.model.logger.name_to_value.items():
                if isinstance(value, (int, float, np.number)) and np.isfinite(value):
                    values[key] = float(value)
            atomic_json(
                self.run_dir / "STATUS.json",
                {
                    "state": "training",
                    "sb3_timesteps": int(self.model.num_timesteps),
                    "target_sb3_timesteps": int(self.locals.get("total_timesteps", 0)),
                    "replay_size": int(self.model.replay_buffer.size()),
                    "elapsed_seconds": time.time() - self.started,
                    "metrics": values,
                    "updated_unix": time.time(),
                },
            )
        return True


def build_model(cfg, env, visual_policy):
    net_arch = [int(cfg.train.layer_size)] * int(cfg.train.num_layers)
    post_linear_modules = [torch.nn.LayerNorm] if cfg.train.use_layer_norm else None
    policy_kwargs = {
        "net_arch": {"pi": net_arch, "qf": net_arch},
        "activation_fn": torch.nn.Tanh,
        "log_std_init": 0.0,
        "post_linear_modules": post_linear_modules,
        "n_critics": int(cfg.train.n_critics),
    }
    return DSRL(
        "MlpPolicy",
        env,
        learning_rate=float(cfg.train.actor_lr),
        buffer_size=int(cfg.train.buffer_size),
        learning_starts=int(cfg.train.learning_starts),
        batch_size=int(cfg.train.batch_size),
        tau=float(cfg.train.tau),
        gamma=float(cfg.train.discount),
        train_freq=int(cfg.train.train_freq),
        gradient_steps=int(cfg.train.utd),
        action_noise=None,
        optimize_memory_usage=False,
        ent_coef="auto" if float(cfg.train.ent_coef) == -1 else float(cfg.train.ent_coef),
        target_update_interval=1,
        target_entropy=(
            "auto" if float(cfg.train.target_ent) == -1 else float(cfg.train.target_ent)
        ),
        use_sde=False,
        sde_sample_freq=-1,
        tensorboard_log=str(Path(cfg.run_dir) / "tensorboard"),
        verbose=1,
        policy_kwargs=policy_kwargs,
        diffusion_policy=visual_policy,
        diffusion_act_dim=(int(cfg.act_steps), int(cfg.action_dim)),
        noise_critic_grad_steps=int(cfg.train.noise_critic_grad_steps),
        critic_backup_combine_type=str(cfg.train.critic_backup_combine_type),
        seed=int(cfg.seed),
        device=str(cfg.device),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    cfg.run_dir = str(Path(args.run_dir).resolve())
    OmegaConf.resolve(cfg)
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    checks = validate_contract(cfg)
    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))

    atomic_json(
        run_dir / "RUN_MANIFEST.json",
        {
            "state": "initializing",
            "algorithm": cfg.algorithm,
            "base_policy_path": cfg.base_policy_path,
            "base_policy_sha256": file_sha256(cfg.base_policy_path),
            "config_path": str(Path(args.config).resolve()),
            "config_sha256": file_sha256(args.config),
            "encoded_dim": int(cfg.encoded_dim),
            "action_chunk": [int(cfg.act_steps), int(cfg.action_dim)],
            "total_timesteps": int(cfg.train.total_timesteps),
            "contract_checks": checks,
            "started_unix": time.time(),
        },
    )

    env = None
    try:
        # Start simulator workers before initializing CUDA in the parent process.
        vec_cls = DummyVecEnv if int(cfg.env.n_envs) == 1 else SubprocVecEnv
        raw_env = make_vec_env(
            lambda: make_visual_robomimic_env(cfg),
            n_envs=int(cfg.env.n_envs),
            vec_env_cls=vec_cls,
            seed=int(cfg.seed) + 1,
        )
        visual_policy = load_encoded_visual_policy(cfg)
        env = EncodedVisualVecEnvWrapper(
            raw_env,
            visual_policy,
            cfg.encoded_dim,
            cfg.act_steps,
            cfg.action_dim,
            cfg.train.action_magnitude,
        )
        first_obs = env.reset()
        if first_obs.shape != (int(cfg.env.n_envs), int(cfg.encoded_dim)):
            raise RuntimeError(f"Unexpected first encoded observation {first_obs.shape}")

        model = build_model(cfg, env, visual_policy)
        collect_visual_prefill(
            model,
            env,
            int(cfg.train.init_rollout_steps),
            visual_policy,
            cfg,
        )
        atomic_json(
            run_dir / "PREFILL.json",
            {
                "state": "complete",
                "rollout_steps": int(cfg.train.init_rollout_steps),
                "n_envs": int(cfg.env.n_envs),
                "replay_size": int(model.replay_buffer.size()),
                "finished_unix": time.time(),
            },
        )

        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        callbacks = [
            CheckpointCallback(
                save_freq=max(1, int(cfg.train.checkpoint_interval) // int(cfg.env.n_envs)),
                save_path=str(checkpoint_dir),
                name_prefix="visual_dsrl_na",
                save_replay_buffer=False,
                save_vecnormalize=False,
            ),
            RunStatusCallback(run_dir),
        ]
        model.learn(total_timesteps=int(cfg.train.total_timesteps), callback=callbacks)
        model.save(str(run_dir / "final_model"))
        model.save_replay_buffer(str(run_dir / "final_replay_buffer.pkl"))
        atomic_json(
            run_dir / "COMPLETED.json",
            {
                "state": "complete",
                "sb3_timesteps": int(model.num_timesteps),
                "replay_size": int(model.replay_buffer.size()),
                "final_model": str(run_dir / "final_model.zip"),
                "final_replay_buffer": str(run_dir / "final_replay_buffer.pkl"),
                "finished_unix": time.time(),
            },
        )
    except Exception as exc:
        atomic_json(
            run_dir / "FAILED.json",
            {
                "state": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "failed_unix": time.time(),
            },
        )
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()

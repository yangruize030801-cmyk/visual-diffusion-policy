import argparse
import json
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

from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from train_visual_dsrl import (
    RunStatusCallback,
    atomic_json,
    build_model,
    collect_visual_prefill,
    file_sha256,
    validate_contract,
)
from visual_dsrl_env import EncodedVisualVecEnvWrapper, make_visual_robomimic_env
from visual_dsrl_policy import load_encoded_visual_policy



class RNGCallback(BaseCallback):
    def __init__(self, directory, every):
        super().__init__()
        self.directory=Path(directory);self.every=int(every)
    def _on_step(self):
        if self.num_timesteps % self.every==0:
            save_rng(self.directory/f'rng_{self.num_timesteps}.pt')
        return True

def save_rng(path):
    nr=np.random.get_state()
    torch.save({'python':random.getstate(),'numpy':(nr[0],nr[1].tolist(),int(nr[2]),int(nr[3]),float(nr[4])),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()},str(path)+'.tmp')
    os.replace(str(path)+'.tmp',path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    cfg.run_dir = str(Path(args.run_dir).resolve())
    OmegaConf.resolve(cfg)
    run_dir = Path(cfg.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    checks = validate_contract(cfg)
    if str(cfg.env.action_input_mode) != "physical":
        raise RuntimeError("Formal training requires physical environment input mode")
    if int(cfg.train.total_timesteps) != 125000:
        raise RuntimeError("Formal target must be exactly 125000 SB3 timesteps")
    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))

    source_files = [
        Path(__file__).resolve(),
        Path(__file__).with_name("visual_dsrl_env.py").resolve(),
        Path(__file__).with_name("visual_dsrl_policy.py").resolve(),
        Path(args.config).resolve(),
    ]
    atomic_json(
        run_dir / "RUN_MANIFEST.json",
        {
            "state": "initializing",
            "algorithm": cfg.algorithm,
            "seed": int(cfg.seed),
            "base_policy_path": cfg.base_policy_path,
            "base_policy_sha256": file_sha256(cfg.base_policy_path),
            "config_path": str(Path(args.config).resolve()),
            "config_sha256": file_sha256(args.config),
            "source_sha256": {str(path): file_sha256(path) for path in source_files},
            "encoded_dim": int(cfg.encoded_dim),
            "action_chunk": [int(cfg.act_steps), int(cfg.action_dim)],
            "total_timesteps": int(cfg.train.total_timesteps),
            "action_contract": {
                "actor_output": f"diffusion_noise_{int(cfg.act_steps)}x{int(cfg.action_dim)}",
                "dsrl_sample_action_output": f"physical_action_{int(cfg.act_steps)}x{int(cfg.action_dim)}",
                "environment_input_mode": "physical",
                "replay_action": "same_physical_action_executed_in_environment",
                "wrapper_redecode": False,
            },
            "starts_from": "clean_visual_dp_plus_fresh_prefill",
            "prior_2k_reused": False,
            "contract_checks": checks,
            "started_unix": time.time(),
        },
    )

    env = None
    try:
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
            action_input_mode=str(cfg.env.action_input_mode),
        )
        first_obs = env.reset()
        if first_obs.shape != (int(cfg.env.n_envs), int(cfg.encoded_dim)):
            raise RuntimeError(f"Unexpected first encoded observation: {first_obs.shape}")

        model = build_model(cfg, env, visual_policy)
        collect_visual_prefill(
            model,
            env,
            int(cfg.train.init_rollout_steps),
            visual_policy,
            cfg,
        )
        if int(model.replay_buffer.size()) != int(cfg.train.init_rollout_steps):
            raise RuntimeError("Fresh prefill replay size mismatch")
        atomic_json(
            run_dir / "PREFILL.json",
            {
                "state": "complete",
                "rollout_steps": int(cfg.train.init_rollout_steps),
                "n_envs": int(cfg.env.n_envs),
                "replay_size": int(model.replay_buffer.size()),
                "action_type": "physical",
                "finished_unix": time.time(),
            },
        )

        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        callbacks = [
            CheckpointCallback(
                save_freq=max(1, int(cfg.train.checkpoint_interval) // int(cfg.env.n_envs)),
                save_path=str(checkpoint_dir),
                name_prefix="visual_dsrl_na_actionfix",
                save_replay_buffer=True,
                save_vecnormalize=False,
            ),
            RunStatusCallback(run_dir),
            RNGCallback(checkpoint_dir, int(cfg.train.checkpoint_interval)),
        ]
        model.learn(
            total_timesteps=int(cfg.train.total_timesteps),
            callback=callbacks,
            reset_num_timesteps=True,
        )
        model.save(str(run_dir / "final_model"))
        model.save_replay_buffer(str(run_dir / "final_replay_buffer.pkl"))
        save_rng(run_dir / "final_rng_state.pt")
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

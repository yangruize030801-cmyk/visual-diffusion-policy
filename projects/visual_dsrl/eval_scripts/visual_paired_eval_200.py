import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

SOURCE = "/home/yrz/visual_dsrl_na/source"
sys.path.insert(0, SOURCE)
# Prefer the project-pinned fork over the environment's pristine SB3 install.
sys.path.insert(0, SOURCE + "/stable-baselines3")

from stable_baselines3 import DSRL
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from train_visual_dsrl import make_visual_robomimic_env
from visual_dsrl_env import EncodedVisualVecEnvWrapper
from visual_dsrl_policy import load_encoded_visual_policy


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_eval(cfg, visual_policy, mode, model_path=None):
    n_envs = 10
    n_steps = 1500
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    raw_env = make_vec_env(
        lambda: make_visual_robomimic_env(cfg),
        n_envs=n_envs,
        vec_env_cls=SubprocVecEnv,
        seed=seed,
    )
    encoded_env = EncodedVisualVecEnvWrapper(
        raw_env,
        visual_policy,
        cfg.encoded_dim,
        cfg.act_steps,
        cfg.action_dim,
        cfg.train.action_magnitude,
    )
    model = None
    if mode == "dsrl":
        # This host's pristine DSRL fork requires the diffusion chunk shape
        # during construction; it is not serialized in older SB3 data blobs.
        model = DSRL.load(
            model_path,
            env=encoded_env,
            device="cuda:0",
            diffusion_act_dim=(int(cfg.act_steps), int(cfg.action_dim)),
        )
        model.diffusion_policy = visual_policy
        model.diffusion_act_chunk = int(cfg.act_steps)
        model.diffusion_act_dim = int(cfg.action_dim)
        model.policy.set_training_mode(False)

    obs = encoded_env.reset()
    episodes = []
    success_seen = np.zeros(n_envs, dtype=np.bool_)
    episode_reward = np.zeros(n_envs, dtype=np.float64)
    noise_generator = torch.Generator(device=visual_policy.device)
    noise_generator.manual_seed(12345)
    with torch.no_grad():
        for step in range(n_steps):
            if mode == "dsrl":
                action, _ = model.predict(obs, deterministic=True)
            else:
                noise = torch.randn(
                    (n_envs, int(cfg.act_steps), int(cfg.action_dim)),
                    generator=noise_generator,
                    device=visual_policy.device,
                )
                action = visual_policy(obs, noise, return_numpy=True).reshape(
                    n_envs, int(cfg.act_steps) * int(cfg.action_dim)
                )
            obs, reward, done, infos = encoded_env.step(action)
            reward = np.asarray(reward, dtype=np.float64)
            episode_reward += reward
            for env_index, info in enumerate(infos):
                success_seen[env_index] |= bool(info.get("is_success", False))
                if done[env_index]:
                    episodes.append(
                        {
                            "env_index": int(env_index),
                            "episode_index": int(len(episodes)),
                            "episode_reward": float(episode_reward[env_index]),
                            "success": bool(success_seen[env_index]),
                        }
                    )
                    success_seen[env_index] = False
                    episode_reward[env_index] = 0.0
            if step % 25 == 0:
                print(f"{mode.upper()}_EVAL_STEP={step}/{n_steps}", flush=True)
    result = {
        "state": "complete",
        "algorithm": "visual_dp" if mode == "dp" else "visual_dsrl_na_actionfix",
        "mode": mode,
        "seed": seed,
        "n_envs": n_envs,
        "n_steps": n_steps,
        "act_steps": int(cfg.act_steps),
        "deterministic": True,
        "num_episodes": len(episodes),
        "successes": int(sum(item["success"] for item in episodes)),
        "success_rate": float(np.mean([item["success"] for item in episodes]))
        if episodes
        else 0.0,
        "avg_episode_reward": float(np.mean([item["episode_reward"] for item in episodes]))
        if episodes
        else 0.0,
        "episodes": episodes,
        "finished_unix": time.time(),
    }
    encoded_env.close()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dsrl-only", action="store_true")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    OmegaConf.resolve(cfg)
    model_path = Path(args.model).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    visual_policy = load_encoded_visual_policy(cfg)
    if args.dsrl_only:
        dp_result = json.loads((output_dir / "visual_dp_result.json").read_text(encoding="utf-8"))
    else:
        print("EVAL_STAGE=dp_start", flush=True)
        dp_result = collect_eval(cfg, visual_policy, "dp")
        print(json.dumps({k: dp_result[k] for k in ("num_episodes", "successes", "success_rate", "avg_episode_reward")}, indent=2), flush=True)
        (output_dir / "visual_dp_result.json").write_text(json.dumps(dp_result, indent=2), encoding="utf-8")
    print("EVAL_STAGE=dsrl_start", flush=True)
    dsrl_result = collect_eval(cfg, visual_policy, "dsrl", str(model_path))
    dsrl_result["model_path"] = str(model_path)
    dsrl_result["model_sha256"] = sha256(model_path)
    print(json.dumps({k: dsrl_result[k] for k in ("num_episodes", "successes", "success_rate", "avg_episode_reward")}, indent=2), flush=True)
    (output_dir / "visual_dsrl_result.json").write_text(json.dumps(dsrl_result, indent=2), encoding="utf-8")
    summary = {
        "state": "complete",
        "config_path": str(Path(args.config).resolve()),
        "base_policy_path": str(Path(cfg.base_policy_path).resolve()),
        "base_policy_sha256": sha256(cfg.base_policy_path),
        "model_path": str(model_path),
        "model_sha256": sha256(model_path),
        "input_contract": "dual_rgb_plus_9d_proprioception_no_object_state",
        "visual_dp": {k: dp_result[k] for k in ("num_episodes", "successes", "success_rate", "avg_episode_reward")},
        "visual_dsrl": {k: dsrl_result[k] for k in ("num_episodes", "successes", "success_rate", "avg_episode_reward")},
        "success_rate_delta": dsrl_result["success_rate"] - dp_result["success_rate"],
        "finished_unix": time.time(),
    }
    (output_dir / "paired_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

SOURCE = "/home/yrz/visual_dsrl_na/source"
sys.path.insert(0, SOURCE)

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


def main():
    run_dir = Path(
        "/home/yrz/visual_dsrl_na/eval/can_visual_dsrl_na_pilot_2k_seed1_v3_stochastic"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    train_cfg_path = "/home/yrz/visual_dsrl_na/source/visual_dsrl_can_pilot.yaml"
    model_path = (
        "/home/yrz/visual_dsrl_na/runs/"
        "can_visual_dsrl_na_pilot_2k_seed1_v3/final_model.zip"
    )
    train_cfg = OmegaConf.load(train_cfg_path)
    n_envs = 10
    n_steps = 375
    act_steps = int(train_cfg.act_steps)
    seed = 42
    print("EVAL_STAGE=config_loaded", flush=True)

    # Match training: start simulator workers before initializing CUDA.
    raw_env = make_vec_env(
        lambda: make_visual_robomimic_env(train_cfg),
        n_envs=n_envs,
        vec_env_cls=SubprocVecEnv,
        seed=seed,
    )
    print("EVAL_STAGE=raw_env_created", flush=True)

    visual_policy = load_encoded_visual_policy(train_cfg)
    encoded_env = EncodedVisualVecEnvWrapper(
        raw_env,
        visual_policy,
        train_cfg.encoded_dim,
        train_cfg.act_steps,
        train_cfg.action_dim,
        train_cfg.train.action_magnitude,
    )
    model = DSRL.load(model_path, env=encoded_env, device="cuda:0")
    model.policy.set_training_mode(False)
    print("EVAL_STAGE=model_loaded", flush=True)

    obs = encoded_env.reset()
    print("EVAL_STAGE=after_reset", flush=True)

    episodes = []
    success_seen = np.zeros(n_envs, dtype=np.bool_)
    episode_reward = np.zeros(n_envs, dtype=np.float64)
    for step in range(n_steps):
        if step % 10 == 0:
            print(f"Processed step {step} of {n_steps}", flush=True)
        noise, _ = model.predict(obs, deterministic=False)
        obs, reward, done, infos = encoded_env.step(noise)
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

    result = {
        "state": "complete",
        "algorithm": "visual_dsrl_na",
        "model_path": model_path,
        "model_sha256": sha256(model_path),
        "seed": seed,
        "n_envs": n_envs,
        "n_steps": n_steps,
        "act_steps": act_steps,
        "save_video": False,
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
    (run_dir / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    np.savez(
        run_dir / "result.npz",
        num_episode=len(episodes),
        eval_success_rate=result["success_rate"],
        eval_episode_reward=result["avg_episode_reward"],
    )
    summary_keys = (
        "num_episodes",
        "successes",
        "success_rate",
        "avg_episode_reward",
    )
    print(json.dumps({key: result[key] for key in summary_keys}, indent=2), flush=True)
    encoded_env.close()


if __name__ == "__main__":
    main()

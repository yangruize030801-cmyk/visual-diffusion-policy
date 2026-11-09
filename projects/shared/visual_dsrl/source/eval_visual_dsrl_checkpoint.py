import argparse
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load("/home/yrz/visual_dsrl_na/source/visual_dsrl_can_125k.yaml")
    n_envs = 10
    n_steps = 375
    seed = 42
    raw_env = make_vec_env(
        lambda: make_visual_robomimic_env(cfg),
        n_envs=n_envs,
        vec_env_cls=SubprocVecEnv,
        seed=seed,
    )
    visual_policy = load_encoded_visual_policy(cfg)
    encoded_env = EncodedVisualVecEnvWrapper(
        raw_env,
        visual_policy,
        cfg.encoded_dim,
        cfg.act_steps,
        cfg.action_dim,
        cfg.train.action_magnitude,
    )
    model = DSRL.load(args.model, env=encoded_env, device="cuda:0")
    model.diffusion_policy = visual_policy
    model.diffusion_act_chunk = int(cfg.act_steps)
    model.diffusion_act_dim = int(cfg.action_dim)
    model.policy.set_training_mode(False)
    obs = encoded_env.reset()

    episodes = []
    success_seen = np.zeros(n_envs, dtype=np.bool_)
    episode_reward = np.zeros(n_envs, dtype=np.float64)
    for step in range(n_steps):
        noise, _ = model.predict(obs, deterministic=args.deterministic)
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
        if step % 25 == 0:
            print(f"EVAL_STEP={step}/{n_steps}", flush=True)

    result = {
        "state": "complete",
        "algorithm": "visual_dsrl_na_actionfix",
        "model_path": str(Path(args.model).resolve()),
        "model_sha256": sha256(args.model),
        "seed": seed,
        "n_envs": n_envs,
        "n_steps": n_steps,
        "act_steps": int(cfg.act_steps),
        "deterministic": bool(args.deterministic),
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
    (output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez(
        output_dir / "result.npz",
        num_episode=len(episodes),
        eval_success_rate=result["success_rate"],
        eval_episode_reward=result["avg_episode_reward"],
    )
    print(json.dumps({key: result[key] for key in ("num_episodes", "successes", "success_rate", "avg_episode_reward")}, indent=2), flush=True)
    encoded_env.close()


if __name__ == "__main__":
    main()

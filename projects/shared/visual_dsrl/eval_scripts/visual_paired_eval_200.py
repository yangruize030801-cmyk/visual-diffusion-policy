"""Paired 200-episode visual DP/DSRL evaluation with one DP decode."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from omegaconf import OmegaConf


SOURCE = Path("/home/yrz/visual_dsrl_na/source")
sys.path[:0] = [str(SOURCE), str(SOURCE / "stable-baselines3")]

from stable_baselines3 import DSRL
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from visual_dsrl_env import EncodedVisualVecEnvWrapper, make_visual_robomimic_env
from visual_dsrl_policy import load_encoded_visual_policy


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class EvaluationAuditWrapper(gym.Wrapper):
    """Expose simulator-state and received-action hashes to the parent process."""

    def __init__(self, env):
        super().__init__(env)
        self._action_digest = hashlib.sha256()
        self._action_chunk_count = 0

    def simulator_state_sha256(self):
        raw_env = self.env.env.env
        state = np.asarray(raw_env.env.sim.get_state().flatten()).copy()
        return hashlib.sha256(state.tobytes()).hexdigest()

    def step(self, action):
        action = np.ascontiguousarray(np.asarray(action, dtype=np.float32))
        self._action_digest.update(action.tobytes())
        self._action_chunk_count += 1
        return self.env.step(action)

    def received_action_audit(self):
        return {
            "chunk_count": self._action_chunk_count,
            "sha256": self._action_digest.hexdigest(),
        }


def make_audited_env(cfg, worker_seed):
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    return Monitor(EvaluationAuditWrapper(make_visual_robomimic_env(cfg)))


def collect_eval(cfg, visual_policy, mode, model_path, n_envs, n_episodes, seed):
    require(n_episodes % n_envs == 0, "n_episodes must be divisible by n_envs")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    raw_env = SubprocVecEnv(
        [partial(make_audited_env, cfg, seed + index) for index in range(n_envs)]
    )
    encoded_env = EncodedVisualVecEnvWrapper(
        raw_env,
        visual_policy,
        cfg.encoded_dim,
        cfg.act_steps,
        cfg.action_dim,
        cfg.train.action_magnitude,
        action_input_mode="physical",
    )
    model = None
    hook = None
    decode_batches = [0]
    expected_action_digests = [hashlib.sha256() for _ in range(n_envs)]
    start = time.time()
    try:
        if mode == "dsrl":
            model = DSRL.load(
                model_path,
                env=encoded_env,
                device=cfg.device,
                diffusion_act_dim=(int(cfg.act_steps), int(cfg.action_dim)),
            )
            model.diffusion_policy = visual_policy
            model.diffusion_act_chunk = int(cfg.act_steps)
            model.diffusion_act_dim = int(cfg.action_dim)
            model.policy.set_training_mode(False)

        hook = visual_policy.base_policy.register_forward_hook(
            lambda *_: decode_batches.__setitem__(0, decode_batches[0] + 1)
        )
        encoded_env.seed(seed)
        observation = encoded_env.reset()
        current_initial_hashes = list(
            raw_env.env_method("simulator_state_sha256")
        )
        require(len(current_initial_hashes) == n_envs, "initial-state audit failed")

        episodes = []
        per_env_episode = np.zeros(n_envs, dtype=np.int64)
        success_seen = np.zeros(n_envs, dtype=np.bool_)
        episode_reward = np.zeros(n_envs, dtype=np.float64)
        generator = torch.Generator(device=visual_policy.device).manual_seed(12345)
        step = 0
        max_steps = (n_episodes // n_envs + 2) * (
            int(cfg.env.max_episode_steps) // int(cfg.act_steps) + 1
        )

        with torch.no_grad():
            while len(episodes) < n_episodes:
                before_decode = decode_batches[0]
                if mode == "dsrl":
                    noise, _ = model.predict(observation, deterministic=True)
                    noise = np.asarray(noise, dtype=np.float32).reshape(
                        n_envs, int(cfg.act_steps), int(cfg.action_dim)
                    )
                else:
                    noise = torch.randn(
                        (n_envs, int(cfg.act_steps), int(cfg.action_dim)),
                        generator=generator,
                        device=visual_policy.device,
                    )

                physical = visual_policy(
                    observation, noise, return_numpy=True
                ).reshape(n_envs, int(cfg.act_steps) * int(cfg.action_dim))
                physical = np.ascontiguousarray(physical, dtype=np.float32)
                require(
                    decode_batches[0] == before_decode + 1,
                    f"{mode}: expected one DP decode in batch {step}",
                )
                wrapper_decodes = encoded_env.action_decode_count
                observation, reward, done, infos = encoded_env.step(physical)
                require(
                    encoded_env.action_decode_count == wrapper_decodes == 0,
                    f"{mode}: environment performed an additional DP decode",
                )
                require(
                    np.array_equal(encoded_env.last_forwarded_physical_actions, physical),
                    f"{mode}: forwarded physical actions differ",
                )
                for env_index in range(n_envs):
                    expected_action_digests[env_index].update(
                        np.ascontiguousarray(physical[env_index]).tobytes()
                    )

                reward = np.asarray(reward, dtype=np.float64)
                episode_reward += reward
                for env_index, info in enumerate(infos):
                    success_seen[env_index] |= bool(info.get("is_success", False))
                    if done[env_index]:
                        episodes.append(
                            {
                                "env_index": int(env_index),
                                "env_episode_index": int(per_env_episode[env_index]),
                                "initial_state_sha256": current_initial_hashes[env_index],
                                "episode_reward": float(episode_reward[env_index]),
                                "success": bool(success_seen[env_index]),
                            }
                        )
                        per_env_episode[env_index] += 1
                        success_seen[env_index] = False
                        episode_reward[env_index] = 0.0

                if np.any(done):
                    reset_hashes = list(raw_env.env_method("simulator_state_sha256"))
                    for env_index in np.flatnonzero(done):
                        current_initial_hashes[env_index] = reset_hashes[env_index]
                step += 1
                if step % 25 == 0 or len(episodes) == n_episodes:
                    print(
                        f"{mode.upper()}_EVAL_STEP={step} "
                        f"EPISODES={len(episodes)}/{n_episodes}",
                        flush=True,
                    )
                require(step <= max_steps, f"{mode}: episode limit was not reached")
                require(len(episodes) <= n_episodes, f"{mode}: episode count overshot")

        worker_audits = list(raw_env.env_method("received_action_audit"))
        for env_index, worker_audit in enumerate(worker_audits):
            require(
                worker_audit["chunk_count"] == step,
                f"{mode}: worker {env_index} action count mismatch",
            )
            require(
                worker_audit["sha256"] == expected_action_digests[env_index].hexdigest(),
                f"{mode}: worker {env_index} received different physical actions",
            )
        require(decode_batches[0] == step, f"{mode}: total decode count mismatch")
        require(encoded_env.action_decode_count == 0, f"{mode}: wrapper decoded actions")
        require(len(episodes) == n_episodes, f"{mode}: incomplete episode set")

        result = {
            "state": "complete",
            "algorithm": "visual_dp" if mode == "dp" else "visual_dsrl_na",
            "mode": mode,
            "seed": seed,
            "n_envs": n_envs,
            "num_episodes": len(episodes),
            "steps_per_env": step,
            "act_steps": int(cfg.act_steps),
            "deterministic_actor": mode == "dsrl",
            "successes": int(sum(item["success"] for item in episodes)),
            "success_rate": float(np.mean([item["success"] for item in episodes])),
            "avg_episode_reward": float(
                np.mean([item["episode_reward"] for item in episodes])
            ),
            "action_input_mode": encoded_env.action_input_mode,
            "policy_decode_batches": decode_batches[0],
            "wrapper_decode_batches": encoded_env.action_decode_count,
            "decoded_action_chunks": decode_batches[0] * n_envs,
            "one_decode_and_physical_forwarding_verified": True,
            "worker_action_audits": worker_audits,
            "episodes": episodes,
            "elapsed_seconds": time.time() - start,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        return result
    finally:
        if hook is not None:
            hook.remove()
        encoded_env.close()


def paired_initial_states(result):
    return {
        (item["env_index"], item["env_episode_index"]): item[
            "initial_state_sha256"
        ]
        for item in result["episodes"]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["can", "square"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-envs", type=int, default=10)
    parser.add_argument("--n-episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    require(not (output_dir / "COMPLETED.json").exists(), "output is already complete")

    cfg = OmegaConf.load(args.config)
    OmegaConf.resolve(cfg)
    model_path = Path(args.model).resolve()
    visual_policy = load_encoded_visual_policy(cfg)

    manifest = {
        "state": "running",
        "task": args.task,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "evaluator_path": str(Path(__file__).resolve()),
        "evaluator_sha256": sha256_file(__file__),
        "visual_env_sha256": sha256_file(SOURCE / "visual_dsrl_env.py"),
        "visual_policy_sha256": sha256_file(SOURCE / "visual_dsrl_policy.py"),
        "config_path": str(Path(args.config).resolve()),
        "config_sha256": sha256_file(args.config),
        "base_policy_path": str(Path(cfg.base_policy_path).resolve()),
        "base_policy_sha256": sha256_file(cfg.base_policy_path),
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "input_contract": "dual_rgb_plus_9d_proprioception_no_object_state",
        "action_contract": "actor_noise_to_one_frozen_dp_decode_to_physical_action",
        "n_envs": args.n_envs,
        "n_episodes_per_method": args.n_episodes,
        "seed": args.seed,
        "device": str(cfg.device),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    atomic_json(output_dir / "RUN_MANIFEST.json", manifest)

    print("EVAL_STAGE=dp_start", flush=True)
    dp_result = collect_eval(
        cfg, visual_policy, "dp", model_path, args.n_envs, args.n_episodes, args.seed
    )
    atomic_json(output_dir / "visual_dp_result.json", dp_result)
    print(
        json.dumps({key: dp_result[key] for key in ("num_episodes", "successes", "success_rate", "elapsed_seconds")}),
        flush=True,
    )

    print("EVAL_STAGE=dsrl_start", flush=True)
    dsrl_result = collect_eval(
        cfg, visual_policy, "dsrl", model_path, args.n_envs, args.n_episodes, args.seed
    )
    atomic_json(output_dir / "visual_dsrl_result.json", dsrl_result)
    print(
        json.dumps({key: dsrl_result[key] for key in ("num_episodes", "successes", "success_rate", "elapsed_seconds")}),
        flush=True,
    )

    dp_states = paired_initial_states(dp_result)
    dsrl_states = paired_initial_states(dsrl_result)
    require(len(dp_states) == args.n_episodes, "DP initial-state keys are incomplete")
    require(dp_states == dsrl_states, "DP and DSRL initial states differ")

    summary = {
        **manifest,
        "state": "complete",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "same_initial_states_verified": True,
        "one_decode_and_physical_forwarding_verified": True,
        "visual_dp": {
            key: dp_result[key]
            for key in ("num_episodes", "successes", "success_rate", "avg_episode_reward")
        },
        "visual_dsrl": {
            key: dsrl_result[key]
            for key in ("num_episodes", "successes", "success_rate", "avg_episode_reward")
        },
        "success_rate_delta": dsrl_result["success_rate"] - dp_result["success_rate"],
    }
    atomic_json(output_dir / "paired_summary.json", summary)
    atomic_json(output_dir / "COMPLETED.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

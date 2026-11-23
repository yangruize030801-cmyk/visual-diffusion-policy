"""Evaluate one distilled visual DP against the task's existing 200-rollout protocol."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf


ROOT = Path("/home/yrz/dual_rgb_dp_distill_four_task")
VISUAL = Path("/home/yrz/visual_dsrl_na")
LIFT_TRANSPORT = Path("/home/yrz/lift_transport_visual")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_map(result):
    return {
        (episode["env_index"], episode.get("env_episode_index", episode.get("episode_index_within_worker"))):
        episode["initial_state_sha256"]
        for episode in result["episodes"]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("square", "lift", "transport"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--n-envs", type=int, default=10)
    args = parser.parse_args()
    if args.episodes <= 0 or args.n_envs <= 0 or args.episodes % args.n_envs:
        raise ValueError("Episode count must be positive and divisible by n-envs")
    if args.episodes == 200 and args.n_envs != 10:
        raise ValueError("The audited 200-rollout protocol requires 10 environments")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_hash = sha256(args.checkpoint)

    if args.task == "square":
        sys.path[:0] = [str(VISUAL / "eval_scripts"), str(VISUAL / "source"),
                        str(VISUAL / "source/dppo"), str(VISUAL / "source/stable-baselines3")]
        from visual_paired_eval_200 import collect_eval
        from visual_dsrl_policy import load_encoded_visual_policy

        cfg_path = VISUAL / "source/visual_dsrl_square_125k.yaml"
        reference_path = VISUAL / "eval/visual_dp_dsrl_200_physical_20261109/square/visual_dp_result.json"
        cfg = OmegaConf.load(cfg_path)
        cfg.base_policy_path = str(args.checkpoint)
        cfg.base_policy_sha256 = checkpoint_hash
        cfg.model.network_path = str(args.checkpoint)
        OmegaConf.resolve(cfg)
        policy = load_encoded_visual_policy(cfg)
        result = collect_eval(cfg, policy, "dp", None, args.n_envs, args.episodes, 42)
    else:
        sys.path[:0] = [str(LIFT_TRANSPORT / "source"), str(LIFT_TRANSPORT / "code"),
                        str(LIFT_TRANSPORT / "code/dppo"), str(LIFT_TRANSPORT / "code/stable-baselines3")]
        from evaluate import evaluate
        from train_visual_dsrl import validate_contract

        cfg_path = LIFT_TRANSPORT / args.task / "config/dsrl.yaml"
        reference_path = LIFT_TRANSPORT / args.task / "eval/visual_dp_result.json"
        cfg = OmegaConf.load(cfg_path)
        cfg.base_policy_path = str(args.checkpoint)
        cfg.base_policy_sha256 = checkpoint_hash
        cfg.model.network_path = str(args.checkpoint)
        OmegaConf.resolve(cfg)
        validate_contract(cfg)
        result = evaluate(cfg, "dp", args.output_dir, None, args.n_envs, args.episodes // args.n_envs)

    if args.episodes == 200:
        reference = json.loads(reference_path.read_text())
        if len(result["episodes"]) != 200 or state_map(result) != state_map(reference):
            raise ValueError("Student and direct visual DP initial states differ")
    result["experiment"] = "distilled_visual_dp_without_dsrl"
    result["teacher_role"] = "training labels only; no teacher or object state at evaluation"
    result["student_checkpoint_sha256"] = checkpoint_hash
    result["reference_result_path"] = str(reference_path)
    result["same_initial_states_verified"] = args.episodes == 200
    result_path = args.output_dir / "student_visual_dp_result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"task": args.task, "episodes": args.episodes,
                      "successes": result["successes"], "success_rate": result["success_rate"],
                      "path": str(result_path)}), flush=True)


if __name__ == "__main__":
    main()

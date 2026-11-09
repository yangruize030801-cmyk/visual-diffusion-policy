"""Inspect actual model, replay and RNG files before formal evaluation."""
import argparse
import io
import json
import pickle
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch


def digest(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_tensors(value):
    if torch.is_tensor(value):
        require(bool(torch.isfinite(value).all()), "nonfinite saved tensor")
        return 1
    if isinstance(value, dict):
        return sum(check_tensors(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(check_tensors(v) for v in value)
    if isinstance(value, float):
        require(np.isfinite(value), "nonfinite saved scalar")
    return 0


def audit_model(path, expected_steps):
    required = {
        "policy.pth", "actor.optimizer.pth", "critic.optimizer.pth",
        "critic_noise.pth", "critic_noise.optimizer.pth",
        "ent_coef_optimizer.pth", "pytorch_variables.pth", "data",
    }
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, "corrupt model ZIP")
        require(required <= set(archive.namelist()), "missing model or optimizer states")
        metadata = json.loads(archive.read("data"))
        require(metadata["num_timesteps"] == expected_steps, "saved model timestep mismatch")
        require(metadata["_n_updates"] > 0, "saved model has no gradient updates")
        counts = {}
        for name in sorted(required - {"data"}):
            state = torch.load(io.BytesIO(archive.read(name)), map_location="cpu", weights_only=True)
            counts[name] = check_tensors(state)
            require(counts[name] > 0, "empty tensor state: " + name)
    return {"sb3_timesteps": expected_steps, "gradient_updates": metadata["_n_updates"],
            "finite_tensor_counts": counts}


def audit_replay(path, expected_size, prefill_steps, encoded_dim, action_size):
    with Path(path).open("rb") as handle:
        replay = pickle.load(handle)
    require(replay.size() == expected_size, "actual replay row count mismatch")
    require(not replay.full and replay.n_envs == 1, "unexpected replay layout")
    require(replay.offline_steps == prefill_steps, "replay prefill boundary mismatch")
    expected_shapes = {
        "observations": (encoded_dim,), "next_observations": (encoded_dim,),
        "actions": (action_size,), "rewards": (), "dones": (), "timeouts": (),
    }
    for name, tail in expected_shapes.items():
        array = getattr(replay, name)
        require(array.shape == (replay.buffer_size, 1) + tail, "replay shape mismatch: " + name)
        for start in range(0, expected_size, 4096):
            rows = array[start:min(start + 4096, expected_size)]
            require(bool(np.isfinite(rows).all()), "nonfinite replay: " + name)
            if name in {"dones", "timeouts"}:
                require(bool(((rows == 0) | (rows == 1)).all()), "invalid replay flag: " + name)
    return {"rows": expected_size, "prefill_steps": prefill_steps,
            "encoded_dim": encoded_dim, "action_size": action_size,
            "all_used_rows_finite": True}


def audit_rng(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require({"python", "numpy", "torch", "cuda"} <= set(state), "incomplete RNG state")
    random.Random().setstate(state["python"])
    nr = state["numpy"]
    np.random.RandomState().set_state((nr[0], np.asarray(nr[1], np.uint32), nr[2], nr[3], nr[4]))
    torch.Generator(device="cpu").set_state(state["torch"])
    require(len(state["cuda"]) > 0, "missing CUDA RNG state")
    for value in state["cuda"]:
        require(value.dtype == torch.uint8 and value.numel() > 0, "invalid CUDA RNG state")
    return {"python_numpy_torch_states_loadable": True, "cuda_states": len(state["cuda"])}


def main():
    from omegaconf import OmegaConf
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    root = Path(args.run_dir)
    completed = json.loads((root / "COMPLETED.json").read_text())
    manifest = json.loads((root / "RUN_MANIFEST.json").read_text())
    cfg = OmegaConf.load(manifest["config_path"])
    steps = int(cfg.train.total_timesteps)
    prefill = int(cfg.train.init_rollout_steps)
    require(steps == 125000 and int(cfg.env.n_envs) == 1, "unexpected formal protocol")
    require(completed["state"] == "complete" and completed["sb3_timesteps"] == steps,
            "DSRL completion count mismatch")
    require(completed["replay_size"] == steps + prefill, "reported replay count mismatch")
    require(manifest["base_policy_sha256"] == digest(cfg.base_policy_path),
            "base policy differs from training manifest")
    require(manifest["config_sha256"] == digest(manifest["config_path"]),
            "config differs from training manifest")
    files = {}
    for name in ["final_model.zip", "final_replay_buffer.pkl", "final_rng_state.pt"]:
        p = root / name
        require(p.is_file() and p.stat().st_size > 0, "missing artifact: " + name)
        files[name] = {"bytes": p.stat().st_size, "sha256": digest(p)}
    report = dict(completed)
    report.update({
        "artifact_checks": {
            "model": audit_model(root / "final_model.zip", steps),
            "replay": audit_replay(root / "final_replay_buffer.pkl", steps + prefill,
                                   prefill, int(cfg.encoded_dim),
                                   int(cfg.act_steps) * int(cfg.action_dim)),
            "rng": audit_rng(root / "final_rng_state.pt"),
        },
        "artifacts": files, "audit_state": "passed", "audited_unix": time.time(),
    })
    p = root / "FINAL_AUDIT.json"
    temp = p.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(p)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

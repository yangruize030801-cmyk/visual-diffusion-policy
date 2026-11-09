#!/usr/bin/env bash
set -Eeuo pipefail

readonly ROOT="/home/yrz/square_visual_dp_dsrl"
readonly CODE="$ROOT/code"
readonly DPPO="$CODE/dppo"
readonly PYTHON="/home/yrz/Transport/work/envs/dsrl39/bin/python"
readonly CONFIG_DIR="$ROOT/config"
readonly CONFIG_NAME="square_dual_rgb_pretrain"
readonly LOG="$ROOT/logs/visual_dp_train.log"
readonly COMPLETE="$ROOT/runs/VISUAL_DP_TRAINING_COMPLETE.json"
readonly FAILED="$ROOT/runs/VISUAL_DP_TRAINING_FAILED.txt"

test -f "$ROOT/data/CONVERSION_COMPLETE.json"
test ! -e "$COMPLETE"
test ! -e "$FAILED"
test "$(git -C "$CODE" rev-parse HEAD)" = "8d21b9cf55459f022c0e769bca1343edd9d30e5a"
test "$(git -C "$DPPO" rev-parse HEAD)" = "86ce51834055c02f9013e60dd4c4275606d82df7"
test "$(git -C "$CODE/stable-baselines3" rev-parse HEAD)" = "10e5d311b5c42fe571ff3eeb72f622ca616a149d"
test -z "$(git -C "$CODE" status --short)"
test -z "$(git -C "$DPPO" status --short)"
test -z "$(git -C "$CODE/stable-baselines3" status --short)"

mkdir -p "$ROOT/runs" "$ROOT/logs"
exec > >(tee -a "$LOG") 2>&1

on_error() {
  status=$?
  printf 'SQUARE_VISUAL_DP_TRAINING_FAILED status=%s time=%s\n' \
    "$status" "$(date -Is)" | tee "$FAILED"
  exit "$status"
}
trap on_error ERR

export PATH="/usr/lib/wsl/lib:${PATH}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MPLBACKEND=Agg
export MUJOCO_PY_MUJOCO_PATH="/home/yrz/.mujoco/mujoco210"
export LD_LIBRARY_PATH="/home/yrz/.mujoco/mujoco210/bin:/usr/lib/wsl/lib:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export WANDB_MODE=disabled
export PYTHONPATH="$CODE:$DPPO:$CODE/stable-baselines3"

cd "$DPPO"
echo "SQUARE_VISUAL_DP_SMOKE_START=True"
"$PYTHON" script/run.py \
  --config-dir="$CONFIG_DIR" \
  --config-name="$CONFIG_NAME" \
  train.n_epochs=1 \
  train.save_model_freq=1 \
  logdir="$ROOT/runs/smoke"
test -f "$ROOT/runs/smoke/checkpoint/state_1.pt"
echo "SQUARE_VISUAL_DP_SMOKE_PASSED=True"

echo "SQUARE_VISUAL_DP_FORMAL_START=True time=$(date -Is)"
"$PYTHON" script/run.py \
  --config-dir="$CONFIG_DIR" \
  --config-name="$CONFIG_NAME"

final_checkpoint="$(find "$ROOT/runs/square_dual_rgb_pretrain_mlp_ta4_td100" -type f -path '*/checkpoint/state_2000.pt' -print -quit)"
test -n "$final_checkpoint"
"$PYTHON" - "$final_checkpoint" "$COMPLETE" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

checkpoint = Path(sys.argv[1]).resolve()
complete = Path(sys.argv[2])
digest = hashlib.sha256()
with checkpoint.open("rb") as handle:
    for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(chunk)
report = {
    "status": "complete",
    "completed_at": datetime.now(timezone.utc).isoformat(),
    "checkpoint": str(checkpoint),
    "checkpoint_bytes": checkpoint.stat().st_size,
    "checkpoint_sha256": digest.hexdigest(),
    "epochs": 2000,
}
complete.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
PY

echo "SQUARE_VISUAL_DP_FORMAL_COMPLETE=True time=$(date -Is)"

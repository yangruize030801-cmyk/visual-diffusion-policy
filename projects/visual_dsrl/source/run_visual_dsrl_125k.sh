#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/yrz/visual_dsrl_na
SOURCE="$ROOT/source"
CONFIG="$SOURCE/visual_dsrl_can_125k.yaml"
PYTHON=/home/yrz/Transport/work/envs/dsrl39/bin/python
RUN_ID=can_visual_dsrl_na_125k_seed1_actionfix_v1
RUN_DIR="$ROOT/runs/$RUN_ID"
PREFLIGHT_DIR="$ROOT/preflight/$RUN_ID"
LOG_DIR="$ROOT/logs"

mkdir -p "$PREFLIGHT_DIR" "$LOG_DIR"
if [[ -e "$RUN_DIR" ]]; then
  echo "RUN_DIR_ALREADY_EXISTS=$RUN_DIR" >&2
  exit 40
fi

export PATH="/usr/lib/wsl/lib:${PATH}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MPLBACKEND=Agg
export MUJOCO_PY_MUJOCO_PATH=/home/yrz/.mujoco/mujoco210
export LD_LIBRARY_PATH="/home/yrz/.mujoco/mujoco210/bin:/usr/lib/wsl/lib:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export D4RL_SUPPRESS_IMPORT_ERROR=1
export WANDB_MODE=disabled
export PYTHONPATH="$SOURCE:$SOURCE/dppo:$SOURCE/stable-baselines3"
cd "$SOURCE"

exec > >(tee -a "$LOG_DIR/$RUN_ID.log") 2>&1
date -Is
echo "VISUAL_DSRL_125K_PIPELINE_STARTED=True"
echo "RUN_DIR=$RUN_DIR"

"$PYTHON" -m py_compile \
  visual_dsrl_model.py \
  visual_dsrl_policy.py \
  visual_dsrl_env.py \
  preflight_visual_dsrl_125k.py \
  train_visual_dsrl_125k.py

"$PYTHON" preflight_visual_dsrl_125k.py \
  --config "$CONFIG" \
  --output-dir "$PREFLIGHT_DIR"

test -f "$PREFLIGHT_DIR/PREFLIGHT_PASSED"
echo "VISUAL_DSRL_125K_TRAINING_START=True"
"$PYTHON" train_visual_dsrl_125k.py \
  --config "$CONFIG" \
  --run-dir "$RUN_DIR"
echo "VISUAL_DSRL_125K_PIPELINE_COMPLETE=True"
date -Is

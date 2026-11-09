#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/yrz/visual_dsrl_na
SOURCE="$ROOT/source"
RUN_DIR="$ROOT/eval/can_visual_dsrl_na_pilot_2k_seed1_v3_stochastic"
LOG="$RUN_DIR/eval.log"

mkdir -p "$RUN_DIR"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MPLBACKEND=Agg
export MUJOCO_PY_MUJOCO_PATH=/home/yrz/.mujoco/mujoco210
export LD_LIBRARY_PATH="/home/yrz/.mujoco/mujoco210/bin:/usr/lib/wsl/lib:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$SOURCE:$SOURCE/dppo:$SOURCE/stable-baselines3"
cd "$SOURCE"
exec > >(tee -a "$LOG") 2>&1
date -Is
echo "VISUAL_DSRL_EVAL_START=True"
/home/yrz/Transport/work/envs/dsrl39/bin/python -m py_compile eval_visual_dsrl_stochastic.py
/home/yrz/Transport/work/envs/dsrl39/bin/python eval_visual_dsrl_stochastic.py
echo "VISUAL_DSRL_EVAL_COMPLETE=True"
date -Is

#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH=/home/yrz/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH:-}
export MUJOCO_GL=egl
ROOT=/home/yrz/visual_dsrl_na
MM=/home/yrz/Transport/work/miniforge3/micromamba
EVAL=$ROOT/eval_scripts/visual_paired_eval_200.py
MASTER=$ROOT/eval/visual_dp_dsrl_200_20260929
mkdir -p "$MASTER"
exec > >(tee -a "$MASTER/master.log") 2>&1
echo "RUN_START=$(date -Is)"
echo "HOST=$(hostname)"
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo "MUJOCO_GL=$MUJOCO_GL"
echo "GPU=$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true)"
run_pair() {
  local name="$1"
  local cfg="$2"
  local model="$3"
  local out="$MASTER/$name"
  mkdir -p "$out"
  echo "${name^^}_START=$(date -Is)"
  "$MM" run -n dsrl39 python "$EVAL" --config "$cfg" --model "$model" --output-dir "$out"
  test -s "$out/visual_dp_result.json"
  test -s "$out/visual_dsrl_result.json"
  test -s "$out/paired_summary.json"
  echo "${name^^}_DONE=$(date -Is)"
}
run_pair can /home/yrz/visual_dsrl_na/source/visual_dsrl_can_125k.yaml /home/yrz/visual_dsrl_na/runs/can_visual_dsrl_na_125k_seed1_actionfix_v1/final_model.zip
run_pair square /home/yrz/visual_dsrl_na/source/visual_dsrl_square_125k.yaml /home/yrz/visual_dsrl_na/runs/square_visual_dsrl_na_125k_seed1_v1/final_model.zip
echo "RUN_DONE=$(date -Is)"
touch "$MASTER/COMPLETED"
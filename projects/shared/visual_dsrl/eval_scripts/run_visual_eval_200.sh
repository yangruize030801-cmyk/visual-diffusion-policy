#!/usr/bin/env bash
set -euo pipefail

export PATH=/home/yrz/Transport/work/envs/dsrl39/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/home/yrz/.mujoco/mujoco210/bin:/usr/lib/wsl/lib:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MPLBACKEND=Agg
export D4RL_SUPPRESS_IMPORT_ERROR=1
export WANDB_MODE=disabled
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

ROOT=/home/yrz/visual_dsrl_na
PYTHON=/home/yrz/Transport/work/envs/dsrl39/bin/python
EVALUATOR=${ROOT}/eval_scripts/visual_paired_eval_200.py
OUTPUT_ROOT=${1:-${ROOT}/eval/visual_dp_dsrl_200_physical}

if [[ -e "${OUTPUT_ROOT}/COMPLETED" ]]; then
  echo "Refusing to overwrite completed evaluation: ${OUTPUT_ROOT}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}"
exec > >(tee -a "${OUTPUT_ROOT}/master.log") 2>&1

echo "RUN_START=$(date -Is)"
echo "HOST=$(hostname)"
echo "GPU=$(/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
sha256sum "${EVALUATOR}"

run_pair() {
  local task="$1"
  local config="$2"
  local model="$3"
  local output="${OUTPUT_ROOT}/${task}"
  echo "${task^^}_START=$(date -Is)"
  "${PYTHON}" -u "${EVALUATOR}" \
    --task "${task}" \
    --config "${config}" \
    --model "${model}" \
    --output-dir "${output}" \
    --n-envs 10 \
    --n-episodes 200 \
    --seed 42
  test -s "${output}/visual_dp_result.json"
  test -s "${output}/visual_dsrl_result.json"
  test -s "${output}/paired_summary.json"
  test -s "${output}/COMPLETED.json"
  echo "${task^^}_DONE=$(date -Is)"
}

run_pair \
  can \
  "${ROOT}/source/visual_dsrl_can_125k.yaml" \
  "${ROOT}/runs/can_visual_dsrl_na_125k_seed1_actionfix_v1/final_model.zip"

run_pair \
  square \
  "${ROOT}/source/visual_dsrl_square_125k.yaml" \
  "${ROOT}/runs/square_visual_dsrl_na_125k_seed1_v1/final_model.zip"

echo "RUN_DONE=$(date -Is)"
touch "${OUTPUT_ROOT}/COMPLETED"

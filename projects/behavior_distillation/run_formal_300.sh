#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/yrz/dual_rgb_dp_distill
SOURCE_ROOT="$ROOT/source/dppo"
PYTHON=/home/yrz/Transport/work/envs/dsrl39/bin/python
DATASET="$ROOT/data/can_dual_rgb_dsrl_teacher_full.npz"
RUN_ROOT="$ROOT/runs/formal_300e_seed42_v1"

if [[ ! -f "$DATASET" ]]; then
    echo "Missing full distillation dataset: $DATASET" >&2
    exit 2
fi
if [[ -e "$RUN_ROOT/RUNNING" || -e "$RUN_ROOT/COMPLETED" ]]; then
    echo "Run marker already exists under $RUN_ROOT" >&2
    exit 3
fi

mkdir -p "$RUN_ROOT"
printf '%s\n' "$$" > "$RUN_ROOT/launcher_pid.txt"
date --iso-8601=seconds > "$RUN_ROOT/RUNNING"

cd "$SOURCE_ROOT"
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

set +e
"$PYTHON" script/run.py \
    --config-path="$ROOT" \
    --config-name=dual_rgb_distill \
    logdir="$RUN_ROOT" \
    train_dataset_path="$DATASET" \
    train_dataset.split=train \
    train.n_epochs=300 \
    train.learning_rate=1e-5 \
    train.teacher_loss_weight=0.25 \
    2>&1 | tee "$RUN_ROOT/train.log"
status=${PIPESTATUS[0]}
set -e

printf '%s\n' "$status" > "$RUN_ROOT/exit_code.txt"
if [[ "$status" -eq 0 ]]; then
    mv "$RUN_ROOT/RUNNING" "$RUN_ROOT/COMPLETED"
else
    mv "$RUN_ROOT/RUNNING" "$RUN_ROOT/FAILED"
fi
exit "$status"

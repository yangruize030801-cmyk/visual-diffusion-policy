#!/usr/bin/env bash
set -uo pipefail

ROOT=/home/yrz/dual_rgb_dp_distill
PYTHON=/home/yrz/Transport/work/envs/dsrl39/bin/python
RUNNER="$ROOT/run_dual_rgb_distill_eval.py"
CHECKPOINT="$ROOT/runs/formal_300e_seed42_v1/checkpoint/state_300.pt"
RUN_NAME=formal_300e_seed42_v1_state300_envfix_eval1
STATUS_DIR="$ROOT/eval_queue/$RUN_NAME"
LOG="$STATUS_DIR/launcher.log"

mkdir -p "$STATUS_DIR"
if [[ -e "$STATUS_DIR/RUNNING" || -e "$STATUS_DIR/COMPLETED" ]]; then
    printf 'Evaluation launcher marker already exists under %s\n' "$STATUS_DIR" >&2
    exit 72
fi
if [[ -e "$ROOT/eval/$RUN_NAME" ]]; then
    printf 'Evaluation output already exists: %s\n' "$ROOT/eval/$RUN_NAME" >&2
    exit 73
fi

rm -f "$STATUS_DIR/FAILED" "$STATUS_DIR/EXIT_CODE"
touch "$STATUS_DIR/RUNNING"
date -Is > "$STATUS_DIR/STARTED_AT"

"$PYTHON" "$RUNNER" \
    --checkpoint "$CHECKPOINT" \
    --mode all \
    --run-name "$RUN_NAME" \
    >"$LOG" 2>&1
rc=$?

printf '%s\n' "$rc" > "$STATUS_DIR/EXIT_CODE"
date -Is > "$STATUS_DIR/FINISHED_AT"
rm -f "$STATUS_DIR/RUNNING"
if [[ "$rc" -eq 0 ]]; then
    touch "$STATUS_DIR/COMPLETED"
else
    touch "$STATUS_DIR/FAILED"
fi
exit "$rc"

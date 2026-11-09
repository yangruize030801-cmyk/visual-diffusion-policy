#!/usr/bin/env bash
set -uo pipefail

root=/home/yrz/dual_rgb_dp_distill
python_bin=/home/yrz/Transport/work/envs/dsrl39/bin/python
log_path="$root/logs/teacher_label_full.log"
exit_path="$root/logs/teacher_label_full.exit_code"

cd "$root" || exit 1
rm -f "$exit_path"
status=0
PYTHONUNBUFFERED=1 "$python_bin" generate_dsrl_teacher_labels.py \
  --batch-size 256 \
  --output "$root/data/can_dual_rgb_dsrl_teacher_full.npz" \
  2>&1 | tee "$log_path" || status=$?
printf '%s\n' "$status" > "$exit_path"
exit "$status"

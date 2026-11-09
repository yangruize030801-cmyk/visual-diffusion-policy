#!/usr/bin/env bash
set -u

readonly ROOT="/home/yrz/square_visual_dp_dsrl"

date -Is
tmux ls 2>&1 || true
printf 'RENDER_EPISODES_WRITTEN='
grep -c 'wrote .* open_fds=' "$ROOT/logs/render_full.log" 2>/dev/null || true
tail -n 6 "$ROOT/logs/render_full.log" 2>/dev/null || true
for marker in \
  "$ROOT/data/image/square_dual_rgb_ph_v141.complete" \
  "$ROOT/data/CONVERSION_COMPLETE.json" \
  "$ROOT/runs/VISUAL_DP_TRAINING_COMPLETE.json" \
  "$ROOT/PIPELINE_FAILED.txt"; do
  if [[ -e "$marker" ]]; then
    echo "MARKER_PRESENT=$marker"
  fi
done
stat -c 'RENDER_OUTPUT_BYTES=%s' \
  "$ROOT/data/image/square_dual_rgb_ph_v141.hdf5" 2>/dev/null || true
pid="$(pgrep -f '[s]quare_dataset_states_to_obs.py' | head -n 1)"
if [[ -n "$pid" ]]; then
  echo "RENDER_PID=$pid"
  printf 'RENDER_OPEN_FDS='
  find "/proc/$pid/fd" -mindepth 1 -maxdepth 1 | wc -l
fi
/usr/lib/wsl/lib/nvidia-smi \
  --query-gpu=name,memory.used,utilization.gpu \
  --format=csv,noheader 2>/dev/null || true
ps -eo pid,etimes,cmd | grep -E \
  '[s]quare_dataset_states_to_obs.py|[s]cript/run.py.*square_dual_rgb_pretrain' || true

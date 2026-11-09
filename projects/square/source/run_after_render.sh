#!/usr/bin/env bash
set -Eeuo pipefail

readonly ROOT="/home/yrz/square_visual_dp_dsrl"
readonly LOG="$ROOT/logs/after_render_pipeline.log"
readonly FAILED="$ROOT/PIPELINE_FAILED.txt"

exec > >(tee -a "$LOG") 2>&1
rm -f "$FAILED"

on_error() {
  status=$?
  printf 'SQUARE_AFTER_RENDER_PIPELINE_FAILED status=%s time=%s\n' \
    "$status" "$(date -Is)" | tee "$FAILED"
  exit "$status"
}
trap on_error ERR

echo "WAITING_FOR_FULL_RENDER=True time=$(date -Is)"
while [[ ! -f "$ROOT/data/image/square_dual_rgb_ph_v141.complete" ]]; do
  if [[ -f "$ROOT/data/image/square_dual_rgb_ph_v141.failed" ]]; then
    echo "Full render failed" >&2
    exit 50
  fi
  sleep 30
done

echo "FULL_RENDER_DETECTED=True time=$(date -Is)"
"$ROOT/source/convert_square_dual_rgb.sh"
"$ROOT/source/run_square_visual_dp.sh"

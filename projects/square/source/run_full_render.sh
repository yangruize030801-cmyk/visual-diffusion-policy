#!/usr/bin/env bash
set -Eeuo pipefail

readonly ROOT="/home/yrz/square_visual_dp_dsrl"
readonly LOG="$ROOT/logs/render_full.log"
readonly FAILED="$ROOT/data/image/square_dual_rgb_ph_v141.failed"

exec > >(tee -a "$LOG") 2>&1
rm -f "$FAILED"
ulimit -n 65536

on_error() {
  status=$?
  printf 'SQUARE_DUAL_RGB_RENDER_FAILED status=%s time=%s\n' \
    "$status" "$(date -Is)" | tee "$FAILED"
  exit "$status"
}
trap on_error ERR

"$ROOT/source/render_square_dual_rgb.sh" full

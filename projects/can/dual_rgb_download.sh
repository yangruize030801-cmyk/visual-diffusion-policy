#!/usr/bin/env bash
set -Eeuo pipefail

readonly DATA_ROOT="/home/yrz/dual_rgb_dp_clean"
readonly DATA_PATH="${DATA_ROOT}/data/image_agentview_eyeinhand.hdf5"
readonly LOG_PATH="${DATA_ROOT}/logs/data_download.log"

mkdir -p "${DATA_ROOT}/data" "${DATA_ROOT}/logs"

if [[ -f "${DATA_PATH}" ]]; then
    stat -c '%s %n' "${DATA_PATH}"
    exit 0
fi

HTTPS_PROXY="http://100.71.16.76:17890" \
HTTP_PROXY="http://100.71.16.76:17890" \
rclone copyto \
    --timeout 60s \
    --contimeout 30s \
    --transfers 1 \
    --checkers 4 \
    --retries 8 \
    --low-level-retries 20 \
    --stats 30s \
    --stats-one-line \
    "transport_data:robomimic_datasets/can/ph/image_agentview_eyeinhand.hdf5" \
    "${DATA_PATH}" \
    >"${LOG_PATH}" 2>&1

actual_size="$(stat -c '%s' "${DATA_PATH}")"
[[ "${actual_size}" == "1020337408" ]]
printf 'DATA_DOWNLOAD_OK size=%s path=%s\n' "${actual_size}" "${DATA_PATH}"

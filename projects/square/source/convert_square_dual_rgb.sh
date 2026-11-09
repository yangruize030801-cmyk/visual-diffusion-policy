#!/usr/bin/env bash
set -Eeuo pipefail

readonly ROOT="/home/yrz/square_visual_dp_dsrl"
readonly PYTHON="/home/yrz/Transport/work/envs/dsrl39/bin/python"
readonly SOURCE_HDF5="$ROOT/data/image/square_dual_rgb_ph_v141.hdf5"
readonly RENDER_COMPLETE="$ROOT/data/image/square_dual_rgb_ph_v141.complete"
readonly OUTPUT_DIR="$ROOT/data/robomimic/square-dual-rgb"
readonly AUDIT_REPORT="$ROOT/logs/hdf5_audit.json"
readonly COMPLETE="$ROOT/data/CONVERSION_COMPLETE.json"

test -f "$RENDER_COMPLETE"
test -f "$SOURCE_HDF5"
if [[ -e "$OUTPUT_DIR" || -e "$COMPLETE" ]]; then
  echo "Refusing to overwrite existing conversion artifacts" >&2
  exit 40
fi

mkdir -p "$ROOT/logs" "$ROOT/data/robomimic"
"$PYTHON" "$ROOT/source/square_dual_rgb_audit.py" \
  "$SOURCE_HDF5" "$AUDIT_REPORT"
"$PYTHON" "$ROOT/source/square_dual_rgb_process_dataset.py" \
  --load-path "$SOURCE_HDF5" \
  --save-dir "$OUTPUT_DIR" \
  --val-split 0.1 \
  --seed 42 \
  --image-size 96

"$PYTHON" - "$OUTPUT_DIR" "$AUDIT_REPORT" "$COMPLETE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

output_dir = Path(sys.argv[1])
audit_report = Path(sys.argv[2])
complete_path = Path(sys.argv[3])


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


audit = json.loads(audit_report.read_text(encoding="utf-8"))
conversion = json.loads(
    (output_dir / "conversion_report.json").read_text(encoding="utf-8")
)
if audit["num_demos"] != 200:
    raise RuntimeError(f"expected 200 demos, got {audit['num_demos']}")
if len(conversion["train_demos"]) != 180 or len(conversion["val_demos"]) != 20:
    raise RuntimeError("expected deterministic 180/20 split")
if conversion["train"]["states_shape"][1] != 9:
    raise RuntimeError("train state dimension is not 9")
if conversion["train"]["actions_shape"][1] != 7:
    raise RuntimeError("train action dimension is not 7")
if conversion["train"]["images_shape"][1:] != [6, 96, 96]:
    raise RuntimeError("train image shape is not [N,6,96,96]")
if not conversion["object_state_excluded"]:
    raise RuntimeError("object state was not excluded")

with np.load(output_dir / "normalization.npz") as normalization:
    required = {"obs_min", "obs_max", "action_min", "action_max"}
    if set(normalization.files) != required:
        raise RuntimeError(f"normalization keys={normalization.files}")
    if normalization["obs_min"].shape != (9,):
        raise RuntimeError("normalization obs dimension is not 9")
    if normalization["action_min"].shape != (7,):
        raise RuntimeError("normalization action dimension is not 7")

artifacts = {}
for name in ("train.npz", "val.npz", "normalization.npz", "conversion_report.json"):
    path = output_dir / name
    artifacts[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}

report = {
    "status": "complete",
    "source_hdf5": audit["dataset"],
    "source_hdf5_sha256": audit["sha256"],
    "num_demos": audit["num_demos"],
    "train_demos": 180,
    "val_demos": 20,
    "camera_keys": ["agentview_image", "robot0_eye_in_hand_image"],
    "state_keys": [
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
    ],
    "state_dim": 9,
    "action_dim": 7,
    "object_state_excluded": True,
    "artifacts": artifacts,
}
complete_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
PY

echo "SQUARE_DUAL_RGB_CONVERSION_COMPLETE=True"

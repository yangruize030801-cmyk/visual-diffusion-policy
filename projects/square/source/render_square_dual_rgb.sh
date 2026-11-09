#!/usr/bin/env bash
set -Eeuo pipefail

readonly ROOT="/home/yrz/square_visual_dp_dsrl"
readonly RAW_DATASET="$ROOT/data/raw/demo_v141.hdf5"
readonly IMAGE_DIR="$ROOT/data/image"
readonly LOG_DIR="$ROOT/logs"
readonly PYTHON="/home/yrz/Transport/work/envs/dsrl39/bin/python"
readonly RENDERER="$ROOT/source/square_dataset_states_to_obs.py"
readonly EXPECTED_RAW_SIZE="59715254"
readonly EXPECTED_RAW_SHA256="53f202c7d6dfc91a4a30964ed7ce63ecd8a4f67818fa02cf0d251e6aeddfc586"

mode="${1:-smoke}"
case "$mode" in
  smoke)
    output_name="square_dual_rgb_ph_v141_smoke1.hdf5"
    trajectory_args=(--n 1)
    ;;
  smoke10)
    output_name="square_dual_rgb_ph_v141_smoke10.hdf5"
    trajectory_args=(--n 10)
    ;;
  full)
    output_name="square_dual_rgb_ph_v141.hdf5"
    trajectory_args=()
    ;;
  *)
    echo "Usage: $0 [smoke|smoke10|full]" >&2
    exit 2
    ;;
esac

output_path="$IMAGE_DIR/$output_name"
report_path="$IMAGE_DIR/${output_name%.hdf5}.audit.json"
complete_path="$IMAGE_DIR/${output_name%.hdf5}.complete"

mkdir -p "$IMAGE_DIR" "$LOG_DIR"
test -f "$RAW_DATASET"
test "$(stat -c '%s' "$RAW_DATASET")" = "$EXPECTED_RAW_SIZE"
echo "$EXPECTED_RAW_SHA256  $RAW_DATASET" | sha256sum --check --status

if [[ -e "$output_path" || -e "$report_path" || -e "$complete_path" ]]; then
  echo "Refusing to overwrite an existing $mode artifact" >&2
  exit 40
fi

export PATH="/usr/lib/wsl/lib:${PATH}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MPLBACKEND=Agg
export MUJOCO_PY_MUJOCO_PATH="/home/yrz/.mujoco/mujoco210"
export LD_LIBRARY_PATH="/home/yrz/.mujoco/mujoco210/bin:/usr/lib/wsl/lib:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export D4RL_SUPPRESS_IMPORT_ERROR=1
ulimit -n 65536

echo "SQUARE_DUAL_RGB_RENDER_START mode=$mode time=$(date -Is)"
"$PYTHON" -u "$RENDERER" \
  --dataset "$RAW_DATASET" \
  --output_name "../image/$output_name" \
  --done_mode 2 \
  --camera_names agentview robot0_eye_in_hand \
  --camera_height 96 \
  --camera_width 96 \
  --exclude-next-obs \
  --compress \
  "${trajectory_args[@]}"

"$PYTHON" - "$output_path" "$report_path" "$mode" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import h5py

dataset_path = Path(sys.argv[1])
report_path = Path(sys.argv[2])
mode = sys.argv[3]
required_obs = {
    "agentview_image": (96, 96, 3),
    "robot0_eye_in_hand_image": (96, 96, 3),
    "robot0_eef_pos": (3,),
    "robot0_eef_quat": (4,),
    "robot0_gripper_qpos": (2,),
}

digest = hashlib.sha256()
with dataset_path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(chunk)

with h5py.File(dataset_path, "r") as handle:
    data = handle["data"]
    demos = sorted(data.keys(), key=lambda name: int(name.split("_")[-1]))
    expected_demos = {"smoke": 1, "smoke10": 10, "full": 200}[mode]
    if len(demos) != expected_demos:
        raise RuntimeError(f"expected {expected_demos} demos, found {len(demos)}")
    total = 0
    for demo_name in demos:
        demo = data[demo_name]
        actions = demo["actions"]
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise RuntimeError(f"{demo_name}: invalid action shape {actions.shape}")
        total += actions.shape[0]
        obs = demo["obs"]
        for key, tail_shape in required_obs.items():
            if key not in obs:
                raise RuntimeError(f"{demo_name}: missing obs/{key}")
            if tuple(obs[key].shape[1:]) != tail_shape:
                raise RuntimeError(
                    f"{demo_name}/obs/{key}: {obs[key].shape}, expected [T,{tail_shape}]"
                )
        if "next_obs" in demo:
            raise RuntimeError(f"{demo_name}: next_obs should be excluded")

    env_args = json.loads(data.attrs["env_args"])
    if env_args["env_name"] != "NutAssemblySquare":
        raise RuntimeError(f"unexpected env_name={env_args['env_name']}")
    if env_args["env_version"] != "1.4.1":
        raise RuntimeError(f"unexpected env_version={env_args['env_version']}")
    camera_names = env_args["env_kwargs"]["camera_names"]
    if camera_names != ["agentview", "robot0_eye_in_hand"]:
        raise RuntimeError(f"unexpected camera_names={camera_names}")

report = {
    "dataset": str(dataset_path),
    "sha256": digest.hexdigest(),
    "bytes": dataset_path.stat().st_size,
    "mode": mode,
    "demos": len(demos),
    "transitions": total,
    "env_name": env_args["env_name"],
    "env_version": env_args["env_version"],
    "camera_names": camera_names,
    "image_shape": [96, 96, 3],
    "action_dim": 7,
    "policy_state_keys": [
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
    ],
    "planned_policy_object_state_excluded": True,
}
report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
PY

touch "$complete_path"
echo "SQUARE_DUAL_RGB_RENDER_COMPLETE mode=$mode time=$(date -Is)"

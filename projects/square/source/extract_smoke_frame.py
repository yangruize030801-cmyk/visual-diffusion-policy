from pathlib import Path

import cv2
import h5py
import numpy as np


DATASET = Path(
    "/home/yrz/square_visual_dp_dsrl/data/image/"
    "square_dual_rgb_ph_v141_smoke1.hdf5"
)
OUTPUT = Path(
    "/home/yrz/square_visual_dp_dsrl/preflight/smoke_dual_rgb_midpoint.png"
)


with h5py.File(DATASET, "r") as handle:
    obs = handle["data/demo_0/obs"]
    agentview = np.asarray(obs["agentview_image"][63])
    eye_in_hand = np.asarray(obs["robot0_eye_in_hand_image"][63])

canvas = np.concatenate((agentview, eye_in_hand), axis=1)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
if not cv2.imwrite(str(OUTPUT), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
    raise RuntimeError(f"failed to write {OUTPUT}")

print(
    f"FRAME_QA_OK path={OUTPUT} shape={canvas.shape} "
    f"min={canvas.min()} max={canvas.max()} mean={canvas.mean():.3f}"
)

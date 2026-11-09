#!/usr/bin/env python3
"""Audit expert-versus-teacher action conflicts in the Can distillation labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ACTION_NAMES = ["x", "y", "z", "rot_x", "rot_y", "rot_z", "gripper"]
QUANTILES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]


def scalar(value) -> float:
    return float(np.asarray(value).item())


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        f"p{int(round(q * 100)):02d}": scalar(np.quantile(values, q))
        for q in QUANTILES
    }


def correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.std() < 1e-12 or right.std() < 1e-12:
        return None
    return scalar(np.corrcoef(left, right)[0, 1])


def vector_direction_stats(
    expert: np.ndarray, teacher: np.ndarray, threshold: float
) -> dict:
    expert_norm = np.linalg.norm(expert, axis=-1)
    teacher_norm = np.linalg.norm(teacher, axis=-1)
    active = (expert_norm > threshold) & (teacher_norm > threshold)
    dot = np.sum(expert * teacher, axis=-1)
    cosine = dot[active] / (expert_norm[active] * teacher_norm[active])
    return {
        "activity_norm_threshold": threshold,
        "active_count": int(active.sum()),
        "active_fraction": scalar(active.mean()),
        "cosine_quantiles": quantiles(cosine),
        "opposite_cosine_lt_0_count": int((cosine < 0).sum()),
        "opposite_cosine_lt_0_fraction_of_active": scalar((cosine < 0).mean()),
        "strong_opposite_cosine_lt_minus_0_5_count": int((cosine < -0.5).sum()),
        "strong_opposite_cosine_lt_minus_0_5_fraction_of_active": scalar(
            (cosine < -0.5).mean()
        ),
        "aligned_cosine_gt_0_5_fraction_of_active": scalar((cosine > 0.5).mean()),
    }


def gripper_stats(expert: np.ndarray, teacher: np.ndarray) -> dict:
    report = {
        "expert_positive_fraction": scalar((expert > 0).mean()),
        "teacher_positive_fraction": scalar((teacher > 0).mean()),
        "expert_saturated_fraction": scalar((np.abs(expert) >= 0.99).mean()),
        "teacher_saturated_fraction": scalar((np.abs(teacher) >= 0.99).mean()),
    }
    for threshold in (0.1, 0.2, 0.5):
        active = (np.abs(expert) > threshold) & (np.abs(teacher) > threshold)
        mismatch = active & (np.signbit(expert) != np.signbit(teacher))
        key = str(threshold).replace(".", "p")
        report[f"threshold_{key}"] = {
            "active_count": int(active.sum()),
            "active_fraction": scalar(active.mean()),
            "opposite_sign_count": int(mismatch.sum()),
            "opposite_sign_fraction_all": scalar(mismatch.mean()),
            "opposite_sign_fraction_active": scalar(mismatch.sum() / max(active.sum(), 1)),
        }
    return report


def per_dimension_stats(expert: np.ndarray, teacher: np.ndarray) -> dict:
    result = {}
    for index, name in enumerate(ACTION_NAMES):
        expert_dim = expert[..., index].reshape(-1)
        teacher_dim = teacher[..., index].reshape(-1)
        difference = teacher_dim - expert_dim
        entry = {
            "expert_mean": scalar(expert_dim.mean()),
            "expert_std": scalar(expert_dim.std()),
            "expert_mean_abs": scalar(np.abs(expert_dim).mean()),
            "teacher_mean": scalar(teacher_dim.mean()),
            "teacher_std": scalar(teacher_dim.std()),
            "teacher_mean_abs": scalar(np.abs(teacher_dim).mean()),
            "teacher_minus_expert_bias": scalar(difference.mean()),
            "mae": scalar(np.abs(difference).mean()),
            "rmse": scalar(np.sqrt(np.mean(difference**2))),
            "correlation": correlation(expert_dim, teacher_dim),
            "abs_difference_quantiles": quantiles(np.abs(difference)),
        }
        for threshold in (0.1, 0.2):
            active = (np.abs(expert_dim) > threshold) & (
                np.abs(teacher_dim) > threshold
            )
            opposite = active & (np.signbit(expert_dim) != np.signbit(teacher_dim))
            key = str(threshold).replace(".", "p")
            entry[f"sign_conflict_threshold_{key}"] = {
                "active_fraction": scalar(active.mean()),
                "opposite_sign_fraction_all": scalar(opposite.mean()),
                "opposite_sign_fraction_active": scalar(
                    opposite.sum() / max(active.sum(), 1)
                ),
            }
        result[name] = entry
    return result


def horizon_stats(expert: np.ndarray, teacher: np.ndarray) -> list[dict]:
    result = []
    for horizon in range(expert.shape[1]):
        difference = teacher[:, horizon] - expert[:, horizon]
        result.append(
            {
                "horizon_index": horizon,
                "mae_all": scalar(np.abs(difference).mean()),
                "rmse_all": scalar(np.sqrt(np.mean(difference**2))),
                "mae_translation": scalar(np.abs(difference[:, :3]).mean()),
                "mae_rotation": scalar(np.abs(difference[:, 3:6]).mean()),
                "mae_gripper": scalar(np.abs(difference[:, 6]).mean()),
                "gripper_opposite_sign_fraction": scalar(
                    (np.signbit(expert[:, horizon, 6]) != np.signbit(teacher[:, horizon, 6])).mean()
                ),
            }
        )
    return result


def temporal_shift_stats(expert: np.ndarray, teacher: np.ndarray) -> list[dict]:
    result = []
    horizon = expert.shape[1]
    for shift in range(-(horizon - 1), horizon):
        teacher_indices = []
        expert_indices = []
        for teacher_index in range(horizon):
            expert_index = teacher_index + shift
            if 0 <= expert_index < horizon:
                teacher_indices.append(teacher_index)
                expert_indices.append(expert_index)
        teacher_slice = teacher[:, teacher_indices]
        expert_slice = expert[:, expert_indices]
        motion_difference = teacher_slice[..., :6] - expert_slice[..., :6]
        gripper_match = np.signbit(teacher_slice[..., 6]) == np.signbit(
            expert_slice[..., 6]
        )
        result.append(
            {
                "teacher_h_compared_to_expert_h_plus_shift": shift,
                "paired_horizon_positions": len(teacher_indices),
                "motion_mae": scalar(np.abs(motion_difference).mean()),
                "motion_rmse": scalar(np.sqrt(np.mean(motion_difference**2))),
                "gripper_sign_match_fraction": scalar(gripper_match.mean()),
            }
        )
    return result


def temporal_consistency(
    teacher: np.ndarray, demo_id: np.ndarray, start_t: np.ndarray
) -> dict:
    index_by_key = {
        (int(demo), int(start)): index
        for index, (demo, start) in enumerate(zip(demo_id, start_t))
    }
    current_indices = []
    next_indices = []
    for index, (demo, start) in enumerate(zip(demo_id, start_t)):
        next_index = index_by_key.get((int(demo), int(start) + 1))
        if next_index is not None:
            current_indices.append(index)
            next_indices.append(next_index)
    current = teacher[np.asarray(current_indices), 1:]
    following = teacher[np.asarray(next_indices), :3]
    difference = following - current
    return {
        "adjacent_sample_pairs": len(current_indices),
        "overlap_mae_all": scalar(np.abs(difference).mean()),
        "overlap_rmse_all": scalar(np.sqrt(np.mean(difference**2))),
        "overlap_mae_translation": scalar(np.abs(difference[..., :3]).mean()),
        "overlap_mae_rotation": scalar(np.abs(difference[..., 3:6]).mean()),
        "overlap_gripper_sign_disagreement_fraction": scalar(
            (np.signbit(current[..., 6]) != np.signbit(following[..., 6])).mean()
        ),
    }


def top_conflicts(
    expert: np.ndarray,
    teacher: np.ndarray,
    demo_id: np.ndarray,
    start_t: np.ndarray,
    count: int = 20,
) -> list[dict]:
    difference = teacher - expert
    score = np.sqrt(np.mean(difference**2, axis=(1, 2)))
    top_indices = np.argsort(score)[-count:][::-1]
    records = []
    for index in top_indices:
        records.append(
            {
                "demo_id": int(demo_id[index]),
                "start_t": int(start_t[index]),
                "chunk_rms": scalar(score[index]),
                "translation_mae": scalar(np.abs(difference[index, :, :3]).mean()),
                "rotation_mae": scalar(np.abs(difference[index, :, 3:6]).mean()),
                "gripper_mae": scalar(np.abs(difference[index, :, 6]).mean()),
                "gripper_opposite_steps": int(
                    np.count_nonzero(
                        np.signbit(expert[index, :, 6])
                        != np.signbit(teacher[index, :, 6])
                    )
                ),
                "expert_chunk": expert[index].tolist(),
                "teacher_chunk": teacher[index].tolist(),
            }
        )
    return records


def chunk_conflict_stats(expert: np.ndarray, teacher: np.ndarray) -> dict:
    gripper_opposite = np.signbit(expert[..., 6]) != np.signbit(teacher[..., 6])

    expert_translation = expert[..., :3]
    teacher_translation = teacher[..., :3]
    expert_norm = np.linalg.norm(expert_translation, axis=-1)
    teacher_norm = np.linalg.norm(teacher_translation, axis=-1)
    translation_active = (expert_norm > 0.15) & (teacher_norm > 0.15)
    cosine = np.sum(expert_translation * teacher_translation, axis=-1) / np.maximum(
        expert_norm * teacher_norm, 1e-12
    )
    translation_opposite = translation_active & (cosine < 0)
    translation_strong_opposite = translation_active & (cosine < -0.5)

    gripper_counts = gripper_opposite.sum(axis=1)
    translation_counts = translation_opposite.sum(axis=1)
    strong_translation_counts = translation_strong_opposite.sum(axis=1)
    expert_positive = expert[..., 6] > 0
    teacher_positive = teacher[..., 6] > 0
    return {
        "gripper_opposite_steps_per_chunk_distribution": {
            str(count): int((gripper_counts == count).sum()) for count in range(5)
        },
        "gripper_any_opposite_step_fraction": scalar((gripper_counts > 0).mean()),
        "gripper_two_or_more_opposite_steps_fraction": scalar(
            (gripper_counts >= 2).mean()
        ),
        "gripper_all_four_opposite_steps_fraction": scalar(
            (gripper_counts == 4).mean()
        ),
        "gripper_sign_contingency_elements": {
            "expert_positive_teacher_positive": int(
                (expert_positive & teacher_positive).sum()
            ),
            "expert_positive_teacher_negative": int(
                (expert_positive & ~teacher_positive).sum()
            ),
            "expert_negative_teacher_positive": int(
                (~expert_positive & teacher_positive).sum()
            ),
            "expert_negative_teacher_negative": int(
                (~expert_positive & ~teacher_positive).sum()
            ),
        },
        "translation_any_opposite_step_fraction": scalar(
            (translation_counts > 0).mean()
        ),
        "translation_two_or_more_opposite_steps_fraction": scalar(
            (translation_counts >= 2).mean()
        ),
        "translation_any_strong_opposite_step_fraction": scalar(
            (strong_translation_counts > 0).mean()
        ),
        "gripper_or_translation_any_opposite_fraction": scalar(
            ((gripper_counts > 0) | (translation_counts > 0)).mean()
        ),
        "gripper_and_translation_any_opposite_fraction": scalar(
            ((gripper_counts > 0) & (translation_counts > 0)).mean()
        ),
    }


def phase_stats(
    expert: np.ndarray,
    teacher: np.ndarray,
    demo_id: np.ndarray,
    start_t: np.ndarray,
) -> list[dict]:
    max_start_by_demo = {
        int(demo): int(start_t[demo_id == demo].max()) for demo in np.unique(demo_id)
    }
    phase = np.asarray(
        [start / max(max_start_by_demo[int(demo)], 1) for demo, start in zip(demo_id, start_t)]
    )
    difference = teacher - expert
    chunk_rms = np.sqrt(np.mean(difference**2, axis=(1, 2)))
    gripper_opposite = np.signbit(expert[..., 6]) != np.signbit(teacher[..., 6])
    expert_translation = expert[..., :3]
    teacher_translation = teacher[..., :3]
    expert_norm = np.linalg.norm(expert_translation, axis=-1)
    teacher_norm = np.linalg.norm(teacher_translation, axis=-1)
    translation_active = (expert_norm > 0.15) & (teacher_norm > 0.15)
    translation_cosine = np.sum(
        expert_translation * teacher_translation, axis=-1
    ) / np.maximum(expert_norm * teacher_norm, 1e-12)
    translation_opposite = translation_active & (translation_cosine < 0)

    result = []
    edges = np.linspace(0.0, 1.0, 6)
    for index in range(5):
        lower = edges[index]
        upper = edges[index + 1]
        if index == 4:
            selected = (phase >= lower) & (phase <= upper)
        else:
            selected = (phase >= lower) & (phase < upper)
        result.append(
            {
                "phase_start": scalar(lower),
                "phase_end": scalar(upper),
                "sample_count": int(selected.sum()),
                "chunk_rms_mean": scalar(chunk_rms[selected].mean()),
                "chunk_rms_median": scalar(np.median(chunk_rms[selected])),
                "gripper_opposite_step_fraction": scalar(
                    gripper_opposite[selected].mean()
                ),
                "gripper_any_opposite_chunk_fraction": scalar(
                    gripper_opposite[selected].any(axis=1).mean()
                ),
                "translation_opposite_fraction_of_active": scalar(
                    translation_opposite[selected].sum()
                    / max(translation_active[selected].sum(), 1)
                ),
            }
        )
    return result


def split_report(
    name: str,
    expert: np.ndarray,
    teacher: np.ndarray,
    demo_id: np.ndarray,
    start_t: np.ndarray,
) -> dict:
    difference = teacher - expert
    absolute = np.abs(difference)
    chunk_rms = np.sqrt(np.mean(difference**2, axis=(1, 2)))
    chunk_mae = absolute.mean(axis=(1, 2))
    report = {
        "name": name,
        "sample_count": int(len(expert)),
        "action_element_count": int(expert.size),
        "overall": {
            "mae": scalar(absolute.mean()),
            "rmse": scalar(np.sqrt(np.mean(difference**2))),
            "teacher_expert_correlation_all_elements": correlation(
                expert.reshape(-1), teacher.reshape(-1)
            ),
            "absolute_difference_quantiles": quantiles(absolute.reshape(-1)),
            "chunk_mae_quantiles": quantiles(chunk_mae),
            "chunk_rms_quantiles": quantiles(chunk_rms),
        },
        "thresholds": {},
        "per_dimension": per_dimension_stats(expert, teacher),
        "per_horizon": horizon_stats(expert, teacher),
        "translation_direction": vector_direction_stats(
            expert[..., :3].reshape(-1, 3), teacher[..., :3].reshape(-1, 3), 0.15
        ),
        "rotation_direction": vector_direction_stats(
            expert[..., 3:6].reshape(-1, 3), teacher[..., 3:6].reshape(-1, 3), 0.15
        ),
        "gripper": gripper_stats(
            expert[..., 6].reshape(-1), teacher[..., 6].reshape(-1)
        ),
        "temporal_shift": temporal_shift_stats(expert, teacher),
        "teacher_temporal_consistency": temporal_consistency(
            teacher, demo_id, start_t
        ),
        "chunk_conflicts": chunk_conflict_stats(expert, teacher),
        "trajectory_phase": phase_stats(
            expert, teacher, demo_id, start_t
        ),
        "top_conflicts": top_conflicts(
            expert, teacher, demo_id, start_t
        ),
    }
    for threshold in (0.1, 0.25, 0.5, 1.0):
        key = str(threshold).replace(".", "p")
        report["thresholds"][f"abs_difference_gt_{key}"] = {
            "element_fraction": scalar((absolute > threshold).mean()),
            "chunk_any_element_fraction": scalar(
                (absolute > threshold).any(axis=(1, 2)).mean()
            ),
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    with np.load(args.dataset, allow_pickle=False) as dataset:
        expert = np.asarray(dataset["expert_chunks"], dtype=np.float64)
        teacher = np.asarray(dataset["teacher_chunks"], dtype=np.float64)
        teacher_valid = np.asarray(dataset["teacher_valid"], dtype=np.bool_)
        is_train = np.asarray(dataset["is_train"], dtype=np.bool_)
        demo_id = np.asarray(dataset["demo_id"], dtype=np.int64)
        start_t = np.asarray(dataset["start_t"], dtype=np.int64)

    report = {
        "dataset": str(args.dataset.resolve()),
        "schema": {
            "action_names": ACTION_NAMES,
            "action_chunk_shape": list(expert.shape[1:]),
            "values_are_student_normalized": True,
        },
        "population": {
            "all_samples": int(len(expert)),
            "train_samples": int(is_train.sum()),
            "train_valid_teacher_samples": int((is_train & teacher_valid).sum()),
            "val_samples": int((~is_train).sum()),
            "val_valid_teacher_samples": int(((~is_train) & teacher_valid).sum()),
        },
        "splits": {},
    }
    for name, mask in (
        ("train_valid_teacher", is_train & teacher_valid),
        ("val_valid_teacher", (~is_train) & teacher_valid),
    ):
        report["splits"][name] = split_report(
            name,
            expert[mask],
            teacher[mask],
            demo_id[mask],
            start_t[mask],
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(args.output)

    train = report["splits"]["train_valid_teacher"]
    summary = {
        "output": str(args.output.resolve()),
        "sample_count": train["sample_count"],
        "mae": train["overall"]["mae"],
        "rmse": train["overall"]["rmse"],
        "chunk_rms_p50": train["overall"]["chunk_rms_quantiles"]["p50"],
        "chunk_rms_p90": train["overall"]["chunk_rms_quantiles"]["p90"],
        "translation_opposite_fraction_active": train["translation_direction"][
            "opposite_cosine_lt_0_fraction_of_active"
        ],
        "rotation_opposite_fraction_active": train["rotation_direction"][
            "opposite_cosine_lt_0_fraction_of_active"
        ],
        "gripper_opposite_fraction_active_0p2": train["gripper"][
            "threshold_0p2"
        ]["opposite_sign_fraction_active"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

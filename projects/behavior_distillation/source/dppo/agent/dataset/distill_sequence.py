"""Sample-level dataset for privileged-policy distillation."""

from collections import namedtuple
import logging

import numpy as np
import torch


log = logging.getLogger(__name__)

DistillBatch = namedtuple(
    "DistillBatch", "expert_actions teacher_actions teacher_valid conditions"
)


class SampleDistillDataset(torch.utils.data.Dataset):
    """Load pre-aligned expert and teacher action chunks from an NPZ file.

    Each row is already one training sample.  Unlike ``StitchedSequenceDataset``,
    this class never reconstructs chunks from adjacent rows, which prevents a
    teacher label from being shifted or crossing a demonstration boundary.
    """

    def __init__(
        self,
        dataset_path,
        horizon_steps=4,
        cond_steps=1,
        img_cond_steps=1,
        use_img=True,
        split="train",
        device="cuda:0",
    ):
        if cond_steps != 1 or img_cond_steps != 1:
            raise ValueError(
                "SampleDistillDataset stores one observation per sample; "
                "cond_steps and img_cond_steps must both be 1"
            )
        if not use_img:
            raise ValueError("dual-RGB distillation requires use_img=True")
        if not str(dataset_path).endswith(".npz"):
            raise ValueError(f"Expected an NPZ dataset, got {dataset_path}")

        self.dataset_path = str(dataset_path)
        self.device = device
        self.horizon_steps = int(horizon_steps)
        self.cond_steps = int(cond_steps)
        self.img_cond_steps = int(img_cond_steps)
        self.use_img = True
        if split not in {"train", "val", "all"}:
            raise ValueError("split must be one of: train, val, all")
        self.split = split

        with np.load(self.dataset_path, allow_pickle=False) as dataset:
            self._require_keys(
                dataset, ("states", "images", "teacher_valid", "is_train")
            )
            expert_key = self._choose_key(dataset, "expert_chunks", "expert_actions")
            teacher_key = self._choose_key(
                dataset, "teacher_chunks", "teacher_actions"
            )

            states = np.asarray(dataset["states"], dtype=np.float32)
            images = np.asarray(dataset["images"])
            expert = np.asarray(dataset[expert_key], dtype=np.float32)
            teacher = np.asarray(dataset[teacher_key], dtype=np.float32)
            teacher_valid = np.asarray(dataset["teacher_valid"], dtype=np.bool_)
            is_train = np.asarray(dataset["is_train"], dtype=np.bool_)

        self._validate_shapes(
            states, images, expert, teacher, teacher_valid, is_train
        )
        self.full_sample_count = int(states.shape[0])
        if split == "train":
            selected = is_train
        elif split == "val":
            selected = ~is_train
        else:
            selected = np.ones_like(is_train, dtype=np.bool_)
        if not selected.any():
            raise ValueError(f"split={split!r} selected no samples")

        if not selected.all():
            states = states[selected]
            images = images[selected]
            expert = expert[selected]
            teacher = teacher[selected]
            teacher_valid = teacher_valid[selected]

        if not np.isfinite(states).all():
            raise ValueError("states contain NaN or Inf")
        if not np.isfinite(expert).all():
            raise ValueError("expert action chunks contain NaN or Inf")
        if teacher_valid.any() and not np.isfinite(teacher[teacher_valid]).all():
            raise ValueError("valid teacher action chunks contain NaN or Inf")

        self.states = torch.from_numpy(states).float().to(device)
        self.images = torch.from_numpy(images).to(device)
        self.expert_actions = torch.from_numpy(expert).float().to(device)
        self.teacher_actions = torch.from_numpy(teacher).float().to(device)
        self.teacher_valid = torch.from_numpy(teacher_valid).bool().to(device)

        valid_count = int(self.teacher_valid.sum().item())
        log.info("Loaded sample-level distillation dataset from %s", self.dataset_path)
        log.info(
            "Split: %s | full samples: %d | selected samples: %d",
            self.split,
            self.full_sample_count,
            len(self),
        )
        log.info(
            "Samples: %d | valid teacher labels: %d (%.2f%%)",
            len(self),
            valid_count,
            100.0 * valid_count / max(len(self), 1),
        )
        log.info(
            "State/image/expert/teacher shapes: %s / %s / %s / %s",
            tuple(self.states.shape),
            tuple(self.images.shape),
            tuple(self.expert_actions.shape),
            tuple(self.teacher_actions.shape),
        )

    @staticmethod
    def _require_keys(dataset, keys):
        missing = [key for key in keys if key not in dataset]
        if missing:
            raise KeyError(f"Distillation dataset is missing keys: {missing}")

    @staticmethod
    def _choose_key(dataset, canonical, alias):
        if canonical in dataset:
            return canonical
        if alias in dataset:
            log.warning("Using legacy key %s; prefer %s", alias, canonical)
            return alias
        raise KeyError(
            f"Distillation dataset needs {canonical!r} (or alias {alias!r})"
        )

    def _validate_shapes(
        self, states, images, expert, teacher, teacher_valid, is_train
    ):
        if states.ndim != 2:
            raise ValueError(f"states must have shape [M,D], got {states.shape}")
        sample_count = states.shape[0]
        if images.ndim != 4 or images.shape[0] != sample_count:
            raise ValueError(
                f"images must have shape [M,C,H,W] with M={sample_count}, "
                f"got {images.shape}"
            )
        expected_action_prefix = (sample_count, self.horizon_steps)
        if expert.ndim != 3 or expert.shape[:2] != expected_action_prefix:
            raise ValueError(
                "expert_chunks must have shape "
                f"[M,{self.horizon_steps},A], got {expert.shape}"
            )
        if teacher.shape != expert.shape:
            raise ValueError(
                f"teacher_chunks shape {teacher.shape} != expert_chunks {expert.shape}"
            )
        if teacher_valid.shape != (sample_count,):
            raise ValueError(
                f"teacher_valid must have shape [M], got {teacher_valid.shape}"
            )
        if is_train.shape != (sample_count,):
            raise ValueError(f"is_train must have shape [M], got {is_train.shape}")

    def __getitem__(self, idx):
        conditions = {
            "state": self.states[idx].unsqueeze(0),
            "rgb": self.images[idx].unsqueeze(0),
        }
        return DistillBatch(
            self.expert_actions[idx],
            self.teacher_actions[idx],
            self.teacher_valid[idx],
            conditions,
        )

    def __len__(self):
        return self.states.shape[0]

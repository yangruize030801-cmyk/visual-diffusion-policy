#!/usr/bin/env python3
"""Small CPU smoke test for the distillation data and masked loss contract."""

from pathlib import Path
import tempfile

import numpy as np
import torch

from agent.dataset.distill_sequence import SampleDistillDataset
from agent.pretrain.train_distill_diffusion_agent import backward_distillation_batch


class ToyDiffusionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.call_sizes = []

    def loss(self, actions, conditions):
        assert actions.shape[0] == conditions["state"].shape[0]
        assert actions.shape[0] == conditions["rgb"].shape[0]
        self.call_sizes.append(actions.shape[0])
        return (actions * self.scale).square().mean()


def main():
    sample_count = 4
    with tempfile.TemporaryDirectory(prefix="distill_smoke_") as tmp:
        dataset_path = Path(tmp) / "synthetic_distill.npz"
        teacher_chunks = np.full((sample_count, 4, 7), 2.0, dtype=np.float32)
        teacher_chunks[1] = np.nan
        np.savez_compressed(
            dataset_path,
            states=np.zeros((sample_count, 9), dtype=np.float32),
            images=np.zeros((sample_count, 6, 8, 8), dtype=np.uint8),
            expert_chunks=np.ones((sample_count, 4, 7), dtype=np.float32),
            teacher_chunks=teacher_chunks,
            teacher_valid=np.asarray([True, False, True, True]),
            is_train=np.asarray([True, True, True, False]),
            demo_id=np.asarray([0, 0, 1, 2], dtype=np.int32),
            start_t=np.asarray([0, 1, 0, 0], dtype=np.int32),
        )

        dataset = SampleDistillDataset(dataset_path, device="cpu")
        assert dataset.full_sample_count == 4
        assert len(dataset) == 3
        assert len(SampleDistillDataset(dataset_path, split="val", device="cpu")) == 1
        batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=3)))
        assert batch.expert_actions.shape == (3, 4, 7)
        assert batch.teacher_actions.shape == (3, 4, 7)
        assert batch.conditions["state"].shape == (3, 1, 9)
        assert batch.conditions["rgb"].shape == (3, 1, 6, 8, 8)

        model = ToyDiffusionModel()
        model.zero_grad()
        losses = backward_distillation_batch(model, batch, teacher_loss_weight=0.25)
        assert model.call_sizes == [3, 2]
        assert losses.valid_count == 2
        assert torch.isclose(losses.expert, torch.tensor(1.0))
        assert torch.isclose(losses.teacher, torch.tensor(4.0))
        assert torch.isclose(losses.total, torch.tensor(2.0))
        assert torch.isclose(model.scale.grad, torch.tensor(4.0))

        model_no_teacher = ToyDiffusionModel()
        model_no_teacher.zero_grad()
        batch_no_teacher = batch._replace(
            teacher_valid=torch.zeros_like(batch.teacher_valid)
        )
        losses_no_teacher = backward_distillation_batch(
            model_no_teacher, batch_no_teacher, teacher_loss_weight=0.25
        )
        assert model_no_teacher.call_sizes == [3]
        assert losses_no_teacher.valid_count == 0
        assert torch.isclose(losses_no_teacher.total, torch.tensor(1.0))
        assert torch.isclose(model_no_teacher.scale.grad, torch.tensor(2.0))

    print("DISTILL_SYNTHETIC_SMOKE_OK")


if __name__ == "__main__":
    main()

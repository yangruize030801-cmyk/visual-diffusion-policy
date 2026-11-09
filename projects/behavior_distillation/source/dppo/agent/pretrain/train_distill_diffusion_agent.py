"""Fine-tune a visual diffusion policy from expert and privileged-teacher chunks."""

from collections import namedtuple
import logging

import numpy as np
import wandb

from agent.pretrain.train_agent import PreTrainAgent, batch_to_device
from util.timer import Timer


log = logging.getLogger(__name__)

DistillLosses = namedtuple(
    "DistillLosses", "total expert teacher valid_count batch_size"
)


def _select_conditions(conditions, mask):
    return {key: value[mask] for key, value in conditions.items()}


def backward_distillation_batch(model, batch, teacher_loss_weight):
    """Accumulate the two loss terms without retaining two vision graphs at once."""
    expert_loss = model.loss(batch.expert_actions, batch.conditions)
    expert_loss.backward()

    valid = batch.teacher_valid.reshape(-1).bool()
    valid_count = int(valid.sum().item())
    if valid_count:
        teacher_conditions = _select_conditions(batch.conditions, valid)
        teacher_loss = model.loss(batch.teacher_actions[valid], teacher_conditions)
        (teacher_loss_weight * teacher_loss).backward()
    else:
        teacher_loss = expert_loss.new_zeros(())

    total_loss = expert_loss.detach() + teacher_loss_weight * teacher_loss.detach()
    return DistillLosses(
        total=total_loss,
        expert=expert_loss.detach(),
        teacher=teacher_loss.detach(),
        valid_count=valid_count,
        batch_size=int(batch.expert_actions.shape[0]),
    )


class TrainDistillDiffusionAgent(PreTrainAgent):
    """Train with expert diffusion loss plus a masked teacher diffusion loss."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.teacher_loss_weight = float(cfg.train.teacher_loss_weight)
        if self.teacher_loss_weight < 0:
            raise ValueError("train.teacher_loss_weight must be non-negative")
        network_path = cfg.model.get("network_path")
        log.info("Visual initialization checkpoint: %s", network_path)
        log.info("Teacher loss weight: %.6f", self.teacher_loss_weight)

    def run(self):
        timer = Timer()
        self.epoch = 1
        cnt_batch = 0

        for _ in range(self.n_epochs):
            total_losses = []
            expert_losses = []
            teacher_losses = []
            valid_samples = 0
            seen_samples = 0

            for batch_train in self.dataloader_train:
                if self.dataset_train.device == "cpu":
                    batch_train = batch_to_device(batch_train)

                self.model.train()
                self.optimizer.zero_grad()
                losses = backward_distillation_batch(
                    self.model, batch_train, self.teacher_loss_weight
                )
                self.optimizer.step()

                total_losses.append(losses.total.item())
                expert_losses.append(losses.expert.item())
                if losses.valid_count:
                    teacher_losses.append(losses.teacher.item())
                valid_samples += losses.valid_count
                seen_samples += losses.batch_size

                if cnt_batch % self.update_ema_freq == 0:
                    self.step_ema()
                cnt_batch += 1

            mean_total = float(np.mean(total_losses))
            mean_expert = float(np.mean(expert_losses))
            mean_teacher = (
                float(np.mean(teacher_losses)) if teacher_losses else 0.0
            )
            valid_fraction = valid_samples / max(seen_samples, 1)

            self.lr_scheduler.step()

            if self.epoch % self.save_model_freq == 0 or self.epoch == self.n_epochs:
                self.save_model()

            if self.epoch % self.log_freq == 0:
                log.info(
                    "%d: total %.6f | expert %.6f | teacher %.6f "
                    "| teacher valid %.2f%% | lr %.3e | t:%.4f",
                    self.epoch,
                    mean_total,
                    mean_expert,
                    mean_teacher,
                    100.0 * valid_fraction,
                    self.optimizer.param_groups[0]["lr"],
                    timer(),
                )
                if self.use_wandb:
                    wandb.log(
                        {
                            "loss/train_total": mean_total,
                            "loss/train_expert": mean_expert,
                            "loss/train_teacher": mean_teacher,
                            "teacher/valid_fraction": valid_fraction,
                            "train/learning_rate": self.optimizer.param_groups[0][
                                "lr"
                            ],
                        },
                        step=self.epoch,
                        commit=True,
                    )

            self.epoch += 1

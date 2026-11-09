# Visual Diffusion Policy

Research code for visual Diffusion Policy and reinforcement-learning-based diffusion steering on the four robosuite tasks **Lift**, **Can**, **Square**, and **Transport**.

The repository contains the task pipelines, visual DSRL-NA implementation, and a separate privileged-teacher-to-visual-student behavior-distillation pipeline. It preserves the source snapshots used in the experiments together with their configuration files and upstream provenance.

## Overview

Diffusion Policy predicts an action chunk from two RGB observations and the robot proprioceptive state. Visual DSRL-NA keeps the visual diffusion policy fixed and learns a policy over the initial diffusion noise using environment rewards. The DSRL-NA value target is distilled from the physical-action critic to the noise critic, so policy improvement does not require backpropagation through the full denoising chain.

The repository also contains an independent behavior-distillation route. A privileged low-dimensional teacher produces action labels, and a visual student is initialized from a visual Diffusion Policy and trained with expert and teacher diffusion objectives. This route is separate from the value distillation used inside DSRL-NA.

## Visual Tasks

| Task | Proprioception | Action | Chunk | Camera views |
|---|---:|---:|---:|---|
| Lift | 9D | 7D | 4 x 7 | agentview, robot0_eye_in_hand |
| Can | 9D | 7D | 4 x 7 | agentview, robot0_eye_in_hand |
| Square | 9D | 7D | 4 x 7 | agentview, robot0_eye_in_hand |
| Transport | 18D | 14D | 8 x 14 | shouldercamera0, shouldercamera1 |

All visual policies use two RGB views (`6 x 96 x 96`) and proprioception only; object-state observations are excluded from the visual policy input. The visual Transport pipeline uses DSRL-NA and is distinct from the earlier low-dimensional Transport DSRL-SAC reproduction.

## Repository Layout

```text
projects/
├── lift/                         # Lift task configuration
├── can/                          # Can task configuration and visual DP pipeline
├── square/                       # Square task configuration and visual DP pipeline
├── transport/                    # Transport task configuration
├── shared/
│   ├── visual_dsrl/              # Shared visual DSRL-NA and upstream framework
│   └── lift_transport_pipeline/  # Shared Lift/Transport data, training, evaluation code
└── behavior_distillation/        # Privileged teacher to visual student training
```

The four task directories are intentionally separate. Shared implementations remain under `projects/shared`; task-specific YAML files live under the corresponding task directory. This keeps the task boundary clear without maintaining divergent copies of common code.

## Getting Started

The experiments were run on Linux with Python 3.9, CUDA, MuJoCo, Robosuite, and Robomimic. The upstream DPPO and Stable-Baselines3 forks are included in the relevant source trees. A minimal environment setup is:

```bash
conda create -n visual-dp python=3.9 -y
conda activate visual-dp
pip install -e "projects/shared/visual_dsrl/source/dppo[robomimic]"
pip install -e projects/shared/visual_dsrl/source/stable-baselines3
```

Provide the task demonstration data, normalization files, visual DP checkpoints, and DSRL checkpoints before launching an experiment.

The main entry points are:

```text
projects/shared/visual_dsrl/source/train_visual_dsrl_125k.py
projects/shared/lift_transport_pipeline/source/run_pipeline.py
projects/shared/lift_transport_pipeline/source/evaluate.py
projects/behavior_distillation/source/dppo/agent/pretrain/train_distill_diffusion_agent.py
```

The original configurations contain paths to the research server and are preserved for provenance. Update those paths before running on another machine. See [docs/RUNNING.md](docs/RUNNING.md) for the task-by-task commands and required external files.

## Evaluation Contract

The formal Lift and Transport evaluator uses `action_input_mode: physical`: the caller decodes the selected noise once with the frozen visual policy, then forwards the resulting physical action to the environment. The paired audit uses the same base policy and initial simulator state for the DP and DSRL rollouts.

The historical Can/Square evaluator scripts are preserved as source snapshots. Their action-routing assumptions are documented separately in [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md).

## Source Provenance

The source snapshot was exported from the research server on 2026-11-09. File-level SHA-256 values, original paths, and the recorded upstream revisions are listed in [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json) and [THIRD_PARTY.md](THIRD_PARTY.md).

Datasets, model checkpoints, replay buffers, generated videos, and training logs are intentionally excluded from this repository. They remain in the original experiment storage and must be supplied separately for reproduction.

## References

- [Diffusion Policy](https://github.com/real-stanford/diffusion_policy)
- [DSRL: Steering Your Diffusion Policy with Latent Space Reinforcement Learning](https://github.com/ajwagen/dsrl)
- [DPPO](https://github.com/irom-princeton/dppo)
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)

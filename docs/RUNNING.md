# Running the Experiments

This repository is a source snapshot of the original Linux experiments. The commands below describe the original layout and entry points; they do not install dependencies or launch training automatically.

## Requirements

- Linux, Python 3.9, CUDA, and a compatible PyTorch installation
- MuJoCo 2.1, Robosuite 1.4.1, and Robomimic 0.3.0
- The included DPPO and Stable-Baselines3 DSRL forks
- The task demonstration data, normalization files, visual DP checkpoints, and DSRL checkpoints
- EGL rendering support for headless evaluation

The original scripts use absolute paths under `/home/yrz`. Replace those paths and the interpreter path when moving the pipeline to another machine.

## Source Mapping

| Task or component | Repository path | Original project |
|---|---|---|
| Lift | `projects/lift` | `/home/yrz/lift_transport_visual/lift` |
| Can | `projects/can` | `/home/yrz/dual_rgb_dp_clean` |
| Square | `projects/square` | `/home/yrz/square_visual_dp_dsrl` |
| Transport | `projects/transport` | `/home/yrz/lift_transport_visual/transport` |
| Shared visual DSRL | `projects/shared/visual_dsrl` | `/home/yrz/visual_dsrl_na` |
| Shared Lift/Transport pipeline | `projects/shared/lift_transport_pipeline` | `/home/yrz/lift_transport_visual` |
| Behavior distillation | `projects/behavior_distillation` | `/home/yrz/dual_rgb_dp_distill` |

## Can and Square

The Can DP configuration is `projects/can/config/dp.yaml`; its original data-processing and evaluation scripts remain in `projects/can`. Square uses `projects/square/config/dp.yaml` and the preprocessing scripts in that directory.

The shared visual DSRL configuration and training code are under `projects/shared/visual_dsrl/source`. Set the DSRL fork before the regular Stable-Baselines3 installation:

```bash
SOURCE=/path/to/visual-diffusion-policy/projects/shared/visual_dsrl/source
export PYTHONPATH="$SOURCE:$SOURCE/dppo:$SOURCE/stable-baselines3"
python "$SOURCE/train_visual_dsrl_125k.py" \
  --config /path/to/visual-diffusion-policy/projects/can/config/dsrl.yaml \
  --run-dir /path/to/new/run
```

Use `projects/square/config/dsrl.yaml` for Square. Run the corresponding preflight script before a long training job.

The formal paired Can/Square evaluation is implemented in `projects/shared/visual_dsrl/eval_scripts/visual_paired_eval_200.py`. On the original research server, run both tasks with:

```bash
bash /home/yrz/visual_dsrl_na/eval_scripts/run_visual_eval_200.sh \
  /home/yrz/visual_dsrl_na/eval/visual_dp_dsrl_200_physical
```

For each task and method, the evaluator uses 10 parallel workers and 20 episodes per worker. It refuses to produce a completion record unless all 200 DP and DSRL initial-state hashes match, each action chunk is decoded exactly once, the environment wrapper performs zero additional decodes, and every worker receives the decoded physical action unchanged.

## Lift and Transport

The shared pipeline is in `projects/shared/lift_transport_pipeline/source`. The task-specific configurations are:

```text
projects/lift/config/dp.yaml
projects/lift/config/dsrl.yaml
projects/transport/config/dp.yaml
projects/transport/config/dsrl.yaml
```

The pipeline entry point is `run_pipeline.py`. It prepares the rendered dual-RGB data, trains the visual DP, runs visual DSRL-NA, and performs the paired evaluator. Use `evaluate.py` directly when only evaluation is required. Lift uses 9D proprioception and a `4 x 7` action chunk; Transport uses 18D proprioception and an `8 x 14` action chunk.

Before running, configure the dataset path, normalization path, base-policy checkpoint, DSRL checkpoint, and `PYTHONPATH` entries for `code`, `code/dppo`, and `code/stable-baselines3`. Do not reuse a non-empty output directory: the original pipeline treats existing formal runs as protected artifacts.

## Behavior Distillation

The [four-task student workflow](../projects/behavior_distillation/four_task/README.md) documents the dissertation's Can, Square, Lift, and Transport student experiments. It includes the saved per-task configurations, fresh student DSRL training, and the paired 200-episode evaluation commands.

The original Can entry points are in `projects/behavior_distillation`:

1. `generate_dsrl_teacher_labels.py` generates labels from the privileged low-dimensional teacher.
2. `validate_full_labels.py` audits the label set.
3. `dual_rgb_distill.yaml` defines the visual student and the teacher-loss weight.
4. `source/dppo/agent/pretrain/train_distill_diffusion_agent.py` implements the distillation trainer.
5. `run_formal_300.sh` is the original training entry point.

The teacher and its checkpoints are external inputs. The deployed visual student does not require privileged object state at inference time.

## Verification Scope

The upload validation checks source hashes, Python syntax, task configuration dimensions, documentation links, and common credential patterns. It does not train a model, run a rollout, or claim that a fresh machine is fully configured. See [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md) for the action-routing and evaluation boundaries.

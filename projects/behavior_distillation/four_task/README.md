# Four-task visual student experiments

For each task, start from its epoch-2,000 visual Diffusion Policy (DP). Train it for 300 more epochs using expert action chunks and a teacher loss weighted by 0.25. The teacher receives robot and ground-truth object states and supplies action chunks aligned to the same demonstration timestep. The Can, Square, and Lift teachers use DSRL-NA. The Transport teacher uses DSRL-SAC. The student receives two RGB views and robot proprioception.

For the second stage, freeze the student and train a fresh visual DSRL-NA actor and critics. The 1,501 replay prefill decisions are separate from the 125,000 training decisions. The visual student supplies the action decoder during both training and evaluation.

| Task | Distilled student DP | Distilled student DP + DSRL-NA |
|---|---:|---:|
| Can | 118/200 (59.0%) | 193/200 (96.5%) |
| Square | 112/200 (56.0%) | 190/200 (95.0%) |
| Lift | 199/200 (99.5%) | 200/200 (100.0%) |
| Transport | 83/200 (41.5%) | 169/200 (84.5%) |

Each row compares the same frozen student checkpoint and the same 200 simulator initial states. The evaluation uses one full diffusion decode per action chunk and forwards the resulting action to the environment. [Recorded scores and artifact hashes](evaluation_summary.json)

## Reproduction on Linux

Use the environment described in [Running the Experiments](../../../docs/RUNNING.md). Provide the task demonstration files, split reports, normalization files, teacher checkpoints and manifests, and visual DP checkpoints before starting. The configuration snapshots retain the original research paths. Copy them before editing paths for a new machine and use fresh directories for outputs. Keep the architecture, observation keys, and normalization compatible with the checkpoints.

Set the following paths from the root of the checkout:

```bash
REPO="$PWD"
DISTILL="$REPO/projects/behavior_distillation"
FOUR_TASK="$DISTILL/four_task"
```

1. Generate the teacher labels. For Can, use `generate_dsrl_teacher_labels.py` in the parent directory. For Square, Lift, and Transport, set the dataset and teacher paths in `SPECS` in `prepare_multitask_labels.py`. The teacher loaders expect the corresponding DSRL research source layout and audited checkpoint records.

   ```bash
   python "$DISTILL/generate_dsrl_teacher_labels.py" --output /path/to/new/can_labels.npz
   python "$FOUR_TASK/prepare_multitask_labels.py" square --output-root /path/to/new/labels
   ```

2. Train the student. Use the task's `distillation.yaml` under `config/<task>/`. The Can label file includes a held-out split and the Can configuration selects the training split. The other label generators select training demonstrations before writing the label file. Specify the corresponding epoch-2,000 visual checkpoint as `model.network_path`.

   ```bash
   cd "$DISTILL/source/dppo"
   PYTHONPATH="$PWD" python script/run.py \
     --config-path=/path/to/copied/task-config --config-name=distillation \
     train_dataset_path=/path/to/task_labels.npz \
     model.network_path=/path/to/original_visual_dp_state_2000.pt \
     logdir=/path/to/new/student_run
   ```

3. Train DSRL-NA. In a copy of the task's `dsrl.yaml`, set `base_policy_path` and `model.network_path` to the frozen student checkpoint and set `base_policy_sha256` to its SHA-256. Also set `normalization_path` and `robomimic_env_cfg_path` to the task files. The training configuration should use `env.action_input_mode: physical`.

   ```bash
   VISUAL="$REPO/projects/shared/visual_dsrl"
   LT="$REPO/projects/shared/lift_transport_pipeline"
   SOURCE="$VISUAL/source"  # Can and Square
   # SOURCE="$LT/source"    # Lift and Transport
   export PYTHONPATH="$SOURCE:$SOURCE/dppo:$SOURCE/stable-baselines3"
   python "$SOURCE/train_visual_dsrl_125k.py" \
     --config /path/to/student_dsrl.yaml --run-dir /path/to/new/dsrl_run
   ```

4. Evaluate the trained policies. Use the same student configuration for both methods. The Can/Square evaluator runs both methods and checks all 200 matched initial states.

   ```bash
   python "$VISUAL/eval_scripts/visual_paired_eval_200.py" \
     --task can --config /path/to/student_dsrl.yaml \
     --model /path/to/new/dsrl_run/final_model.zip \
     --output-dir /path/to/new/evaluation --n-envs 10 --n-episodes 200 --seed 42
   ```

   For Lift and Transport, run the two modes in the same new evaluation directory. The second call checks the stored DP result against the DSRL result.

   ```bash
   python "$LT/source/evaluate.py" --config /path/to/student_dsrl.yaml \
     --mode dp --output-dir /path/to/new/evaluation --n-envs 10 --episodes-per-worker 20
   python "$LT/source/evaluate.py" --config /path/to/student_dsrl.yaml \
     --mode dsrl --model /path/to/new/dsrl_run/final_model.zip \
     --output-dir /path/to/new/evaluation --n-envs 10 --episodes-per-worker 20
   ```

## Research server entry points

`run_multitask_students.py`, `evaluate_multitask_student.py`, and `eval_distilled_student_200.py` preserve the original student training and evaluation entry points. `student_dsrl/` contains the original queue, preflight, smoke evaluator, and Lift scheduling script. These scripts expect the original server tree, output manifests, and CUDA environment. Use the per-stage commands above for a fresh checkout.

The recorded results are for the saved checkpoints. The original adaptation code writes the vectorized environment's post-reset observation into replay on prefill timeouts. The formal evaluators score completed episodes independently of that training-time replay path.

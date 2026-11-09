# 运行入口与环境迁移

源码按原实验目录归档，未批量改写代码中的服务器绝对路径。下面列出原运行方式，便于在原服务器定位，或在新机器配置后使用；此次上传没有执行这些训练命令。

## 目录映射

| 仓库目录 | 原服务器目录 |
|---|---|
| `projects/visual_dp_can` | `/home/yrz/dual_rgb_dp_clean` |
| `projects/visual_dp_square` | `/home/yrz/square_visual_dp_dsrl` |
| `projects/visual_dsrl` | `/home/yrz/visual_dsrl_na` |
| `projects/behavior_distillation` | `/home/yrz/dual_rgb_dp_distill` |
| `projects/lift_transport_visual` | `/home/yrz/lift_transport_visual` |

Can、DSRL 和蒸馏的依赖在 `source/dppo`、`source/stable-baselines3`；Square 对应 `code/dppo`、`code/stable-baselines3`。它们已作为普通源码文件纳入版本控制。

## 环境与外部文件

原运行环境为 Linux / Python 3.9 / CUDA。依赖版本与可选依赖分别见各分支的 `dppo/pyproject.toml` 和 `stable-baselines3/pyproject.toml`。原始入口还涉及 MuJoCo 2.1、Robosuite、Robomimic、EGL 渲染和项目自己的图像包装器；新机器需要单独安装这些运行依赖及其资源。

运行前需要配置以下路径和文件：

- YAML 中的示教数据、标签 NPZ、模型 checkpoint、归一化文件和环境 JSON。
- Python/脚本中的 `/home/yrz/...` 根目录及原 conda 环境解释器。
- 低维教师标注入口引用的 `/home/yrz/Can` 教师运行及相应 manifest/checkpoint。
- MuJoCo 库路径、图像渲染环境变量和 CUDA/PyTorch 兼容环境。
- 新训练的输出目录；正式训练入口会拒绝覆盖非空目录。

模型与归一化文件有哈希检查，迁移时应提供对应的原始文件；更换模型属于新的运行配置。此仓库未上传数据集、模型权重或原训练输出，也不声称仅克隆仓库就具备全部运行条件。

## Can 视觉 DP

配置：`projects/visual_dp_can/dual_rgb_pretrain.yaml`、`dual_rgb_eval.yaml`。

原预训练入口：

```bash
cd /home/yrz/dual_rgb_dp_clean/source/dppo
python script/run.py \
  --config-path=/home/yrz/dual_rgb_dp_clean \
  --config-name=dual_rgb_pretrain
```

数据处理入口为 `dual_rgb_process_dataset.py`，输入审计入口为 `dual_rgb_audit.py`。

## Square 视觉 DP

入口位于 `projects/visual_dp_square/source`：

- `square_dataset_states_to_obs.py`：从状态恢复图像观测。
- `square_dual_rgb_process_dataset.py`：数据转换。
- `run_square_visual_dp.sh`：检查、CUDA smoke 和预训练流程。

配置位于 `projects/visual_dp_square/config`。保留的 `.sh` 使用原目录与 Python 环境，需要在新机器迁移这些路径后运行。

## 视觉 DSRL-NA

主要配置为 `projects/visual_dsrl/source/visual_dsrl_can_125k.yaml` 和 `visual_dsrl_square_125k.yaml`。原环境中应使项目的 DSRL fork 优先于普通 SB3：

```bash
SOURCE=/home/yrz/visual_dsrl_na/source
export PYTHONPATH="$SOURCE:$SOURCE/dppo:$SOURCE/stable-baselines3"

python "$SOURCE/preflight_visual_dsrl_125k.py" \
  --config "$SOURCE/visual_dsrl_can_125k.yaml" \
  --output-dir /path/to/new/preflight

python "$SOURCE/train_visual_dsrl_125k.py" \
  --config "$SOURCE/visual_dsrl_can_125k.yaml" \
  --run-dir /path/to/new/training_run
```

上面 `/path/to/new/...` 是需要选择的新输出位置。正式 shell 入口 `source/run_visual_dsrl_125k.sh` 还包含原环境的渲染变量及训练前检查。评估脚本的噪声/物理动作接口必须单独核对，见 [实现说明](IMPLEMENTATION_NOTES.md)。

## Lift / Transport 视觉流程

原服务器根目录为 `/home/yrz/lift_transport_visual`。共享流程位于 `source/`，依赖位于 `code/`；两任务的配置分别在 `lift/config/`、`transport/config/`。主要入口：

- `source/prepare_data.py`：双 RGB 与本体状态数据转换，按轨迹划分训练/验证集。
- `source/train_dp.py`：视觉 DP 预训练及 optimizer、scheduler、RNG 续训状态。
- `source/train_visual_dsrl_125k.py`：视觉 DSRL-NA 训练。
- `source/evaluate.py`：DP/DSRL 成对评估，显式传入物理动作，检查唯一一次解码。
- `source/run_pipeline.py`：原数据、预检、训练、评估与审计流程。
- `lift/config/{dp,dsrl}.yaml`、`transport/config/{dp,dsrl}.yaml`：两任务实际配置。

Lift 使用 9D 本体状态与 `4×7` 动作块；Transport 使用 18D 与 `8×14`。两者都使用双 RGB，Transport 的相机为两个肩部相机。`source/make_configs.py` 还引用原 Can/Square 配置模板，迁移时需要一并对应这些路径。

完整队列会启动数据处理和训练；此次整理不启动该队列。重评或续训前应先检查对应配置、已保存输出及原保护条件。

## 行为蒸馏

对应 `projects/behavior_distillation`：

1. `generate_dsrl_teacher_labels.py`：读取低维教师，为视觉示教样本生成动作标签。
2. `validate_full_labels.py`：检查标签数据。
3. `dual_rgb_distill.yaml`：学生模型、输入和损失配置。
4. `run_formal_300.sh`：原 300-epoch 学生训练入口。
5. `run_dual_rgb_distill_eval.py`：学生评估包装入口。

核心 trainer 位于 `source/dppo/agent/pretrain/train_distill_diffusion_agent.py`，dataset 位于 `source/dppo/agent/dataset/distill_sequence.py`。

原训练调用：

```bash
cd /home/yrz/dual_rgb_dp_distill/source/dppo
python script/run.py \
  --config-path=/home/yrz/dual_rgb_dp_distill \
  --config-name=dual_rgb_distill \
  logdir=/path/to/new/distillation_run
```

## 此次上传的验证

所有导出源码逐文件与服务器 SHA-256 核对；Python 文件做语法解析；Git 提交与远端 commit 一致性在上传时检查。本次没有重新安装 Linux GPU 环境、运行 smoke、启动训练或进行 rollout，因此不把语法通过解释为已完成端到端运行验证。

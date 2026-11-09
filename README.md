# visual diffusion policy

覆盖 **Lift、Can、Square、Transport 四个视觉任务**的双相机 Diffusion Policy、视觉 DSRL-NA，以及低维教师到视觉学生的行为蒸馏代码。

本仓库于 2026-11-09 从研究服务器 `NB-Acer-81079026` 只读导出。源码与配置按实验用途归档，原文件按字节保留。原始位置、导出时间及 SHA-256 见 [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)。数据集、模型权重、replay buffer、视频和训练输出保留在原位置。

## 方法与任务

1. **视觉 DP**：从人类示范学习扩散策略，输入为双路 RGB 和机器人本体状态。
2. **视觉 DP + DSRL-NA**：冻结视觉编码器和 DP 动作解码器，利用环境奖励训练初始噪声策略。物理动作价值到噪声价值的蒸馏属于官方 DSRL-NA 算法。
3. **教师到视觉学生的行为蒸馏**：低维特权教师生成动作标签，视觉学生从预训练 DP 初始化，更新编码器与去噪器。已导出的配置使用专家 diffusion loss 加 `0.25 × teacher diffusion loss`，教师项使用有效标签子集。

四个任务均有视觉 DP / 视觉 DSRL 实验。价值蒸馏和行为蒸馏的教师、学生、训练目标不同；不能仅凭“蒸馏”这一简称推断某次实验采用了哪条路线。具体方法应以对应训练入口与配置为准。

| 视觉任务 | 本体状态维度 | 动作维度 | 动作块 | 相机 |
|---|---:|---:|---|---|
| Lift | 9 | 7 | `4 × 7` | agentview、robot0_eye_in_hand |
| Can | 9 | 7 | `4 × 7` | agentview、robot0_eye_in_hand |
| Square | 9 | 7 | `4 × 7` | agentview、robot0_eye_in_hand |
| Transport | 18 | 14 | `8 × 14` | shouldercamera0、shouldercamera1 |

图像均为双 RGB `6 × 96 × 96`；策略的本体状态输入不含物体真值。Transport 的视觉 DSRL-NA 与早期低维 Transport DSRL-SAC 实验分别保存。

## 目录

| 路径 | 内容 | 原服务器项目 |
|---|---|---|
| [projects/visual_dp_can](projects/visual_dp_can) | Can 双 RGB DP 数据处理、训练与评估配置 | `/home/yrz/dual_rgb_dp_clean` |
| [projects/visual_dp_square](projects/visual_dp_square) | Square 图像生成、数据转换和视觉 DP 训练 | `/home/yrz/square_visual_dp_dsrl` |
| [projects/visual_dsrl](projects/visual_dsrl) | Can/Square 视觉 DSRL-NA；通用 DSRL 框架及四任务低维配置 | `/home/yrz/visual_dsrl_na` |
| [projects/lift_transport_visual](projects/lift_transport_visual) | Lift/Transport 视觉数据处理、DP、DSRL-NA 与成对评估 | `/home/yrz/lift_transport_visual` |
| [projects/behavior_distillation](projects/behavior_distillation) | 教师标注、视觉学生训练、标签检查和学生评估 | `/home/yrz/dual_rgb_dp_distill` |
| [docs/RUNNING.md](docs/RUNNING.md) | 核心入口、原运行方式与迁移要求 | — |
| [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md) | 输入维度、动作接口、两类蒸馏和评估版本边界 | — |
| [THIRD_PARTY.md](THIRD_PARTY.md) | 上游来源、版本与许可证位置 | — |

各实验实际使用的 DSRL、DPPO 和 SB3 fork 源码保留在相应 `source/` 或 `code/` 目录。它们作为普通文件纳入版本控制，便于追溯各分支的实际实现。Lift/Transport 的项目内部目录软链接在导出时展开为普通文件，映射保存在 manifest 中。

## 从哪里开始读

- 视觉输入与物理动作执行：[visual_dsrl_env.py](projects/visual_dsrl/source/visual_dsrl_env.py)。
- 冻结 DP、视觉编码与噪声解码：[visual_dsrl_policy.py](projects/visual_dsrl/source/visual_dsrl_policy.py)。
- DSRL-NA 核心：[dsrl.py](projects/visual_dsrl/source/stable-baselines3/stable_baselines3/dsrl/dsrl.py)。
- Can/Square 正式训练：[train_visual_dsrl_125k.py](projects/visual_dsrl/source/train_visual_dsrl_125k.py)。
- Lift/Transport 流程：[run_pipeline.py](projects/lift_transport_visual/source/run_pipeline.py) 和 [evaluate.py](projects/lift_transport_visual/source/evaluate.py)。
- 低维教师标注：[generate_dsrl_teacher_labels.py](projects/behavior_distillation/generate_dsrl_teacher_labels.py)。
- 行为蒸馏训练器：[train_distill_diffusion_agent.py](projects/behavior_distillation/source/dppo/agent/pretrain/train_distill_diffusion_agent.py)。
- 行为蒸馏配置：[dual_rgb_distill.yaml](projects/behavior_distillation/dual_rgb_distill.yaml)。

## 环境与验证范围

原实验使用 Linux、Python 3.9、CUDA、MuJoCo、Robosuite 和 Robomimic。依赖保存在各分支的 `dppo/pyproject.toml` 和 `stable-baselines3/pyproject.toml` 中。原入口包含服务器绝对路径；换机器需要配置数据、checkpoint、归一化、模拟器与 Python 路径，见 [运行说明](docs/RUNNING.md)。

此次整理检查源码哈希、Python 语法、提交范围和常见凭据模式，不重新训练或执行 rollout。历史评估入口的适用范围见 [实现说明](docs/IMPLEMENTATION_NOTES.md)。

## 上游致谢

- [DSRL](https://github.com/ajwagen/dsrl)：官方 DSRL-NA / DSRL-SAC 算法与基础实现。
- [DSRL 的 DPPO fork](https://github.com/ajwagen/dppo-dsrl) 与 [DPPO](https://github.com/irom-princeton/dppo)：扩散策略训练和视觉网络基础。
- [DSRL 的 SB3 fork](https://github.com/ajwagen/stable-baselines3-dsrl) 与 [Stable Baselines3](https://github.com/DLR-RM/stable-baselines3)：强化学习基础设施。

保留上游许可证和 NOTICE，项目自行编写的文件未另行指定开源许可证。

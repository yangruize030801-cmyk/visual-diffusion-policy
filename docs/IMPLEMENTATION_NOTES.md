# 实现说明

## 四任务视觉设置

四个视觉任务为 Lift、Can、Square、Transport。都使用双 RGB `[6,96,96]` 与本体状态，不把物体真值输入视觉策略。

Lift、Can、Square 的本体状态为 9D，视觉特征与状态拼接为 265D 条件表示，动作块为 `4×7`。Transport 为双臂任务，本体状态为 18D，条件表示为 274D，动作块为 `8×14`。不能把前三个任务的维度写成全部任务的固定要求。

actor 选择动作块形状的初始噪声；冻结 DP 根据条件和噪声输出物理动作。正式视觉 DSRL-NA 训练要求经验池动作与环境执行的物理动作一致，配置为 `action_input_mode: physical`。调用者和环境包装器必须约定传入的是噪声还是物理动作，每次控制决策只完成一次 DP 解码。

## DSRL-NA 内部的价值蒸馏

DSRL-NA 有三类更新：

1. 使用环境 transition 学习物理动作价值。
2. 对观测与新采样噪声，用冻结 DP 得到动作；动作价值网络提供停止梯度的价值监督，噪声价值网络回归这个监督。
3. 根据噪声价值与熵项更新 actor；actor 更新不需要通过完整 DP 去噪链反向传播。

第 2 项属于官方 DSRL-NA 的价值蒸馏。Lift/Transport 后续视觉流程也使用 DSRL-NA；早期低维 Transport 的 DSRL-SAC 配置不代表后续视觉 Transport 使用同一种算法。

## 教师到视觉学生的行为蒸馏

`projects/behavior_distillation` 保存另外实现的行为迁移代码。已导出的 Can 教师接收 9D 本体状态与 14D 物体状态，使用低维 DP + DSRL-NA 生成 `4×7` 动作标签。标签经教师尺度、物理尺度、学生尺度之间的转换后用于视觉学生训练。

学生接收双 RGB 与 9D 本体状态，从视觉 DP 初始化并更新编码器与去噪器。专家动作和教师动作分别计算 diffusion noise-prediction loss；总损失为专家项加 `0.25` 倍教师项。教师项使用 `teacher_valid` 子集；该掩码检查标签数值和范围，不保证任务质量。部署视觉学生不需要低维教师或物体真值。

这份行为蒸馏配置与视觉 DSRL-NA 的训练入口分别保存。四个任务有视觉实验，不等于已经核实四个任务都使用了这份 Can 教师标注与学生训练配置。

## 评估版本与动作接口

四个任务最新使用的正式评估遵循同一个动作约定：DSRL actor 选择初始噪声，冻结的视觉 Diffusion Policy 在调用方解码一次，得到的物理动作直接发送给环境。

Can/Square 的正式 200-episode 入口为 `projects/shared/visual_dsrl/eval_scripts/visual_paired_eval_200.py`。每种方法使用 10 个并行 worker，每个 worker 跑 20 个 episode。评估器显式设置 `action_input_mode='physical'`，通过 forward hook 要求每批动作只调用一次冻结 DP，要求环境包装器的解码次数为零，并比较主进程发送动作与每个 worker 实际接收动作的 SHA-256。DP 与 DSRL 的 200 个初始模拟器状态按 `(worker, episode)` 逐一比较，全部一致后才写入完成记录。

Can/Square 的视频工具 `projects/shared/visual_dsrl/videos_ppt/source/render_can_square_pairs.py` 和 `render_can_square_visual10.py` 使用同一单次解码约定，并额外记录逐 rollout 的视频与动作轨迹。

Lift/Transport 的 `projects/shared/lift_transport_pipeline/source/evaluate.py` 显式使用 `action_input_mode='physical'`，在调用方解码一次，并要求包装器解码次数为零以及物理动作原样转发。成对审计检查两种方法使用相同的基础 DP 哈希和每个 episode 的初始状态哈希。

性能结果应按正式评估器、运行配置、checkpoint 哈希和输出审计记录共同判断。只有代码存在或小规模自检通过，不能代替完整的 200-episode 结果。

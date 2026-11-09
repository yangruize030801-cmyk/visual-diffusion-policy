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

历史 Can/Square 入口 `projects/shared/visual_dsrl/eval_scripts/visual_paired_eval_200.py` 和 `projects/square/source/square_visual_paired_eval.py` 按服务器原样归档。其 DP 分支先调用 `visual_policy`，再把动作传入未显式指定 `action_input_mode` 的包装器；包装器默认接收噪声，因此源码存在再次解码的路径。单独看到训练 YAML 的 `physical` 设置不能证明另一个评估入口也使用该设置。

上述判断针对这两个保留的历史脚本，不能据此认定 PPT 的全部 200-rollout 结果都由这两个版本产生，也不能套用到后续 Lift/Transport 评估。

Lift/Transport 后续 `projects/shared/lift_transport_pipeline/source/evaluate.py` 显式将包装器设为 `physical`，在调用者中解码一次，并检查包装器解码次数为零和物理动作原样转发。成对审计检查两种方法的基础 DP 哈希，以及每个 episode 的模拟器初始状态哈希。已有正式记录包含每种方法每个任务 200 个 episode。

此次整理未修改训练/评估算法，也未重跑实验。性能结果应按具体脚本、运行配置、checkpoint 和输出审计记录判断。

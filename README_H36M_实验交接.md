# siMLPe 实验交接 · Human3.6M

更新于 2026-11-02。当前项目根目录为 D:\siMLPe1。本文中的相对路径均从这里开始。最近一轮 FD 训练和测试均已结束。

## 先找到对应版本

| 要找的内容 | 位置 |
|---|---|
| 纯 MLP 复现入口 | [exps/baseline_h36m](exps/baseline_h36m/)；model.py 和 mlp.py 定义网络，config.py 管配置，train.py 训练，test.py 评估 |
| 原始完整 FD 版本 | [训练、评估与配置](exps/fd_simlpe_h36m/)，模型在 lib/models/fd_simlpe.py，动力学更新在 lib/models/fd_dynamics.py，骨架与旋转运算在 lib/geometry/ |
| 完整 FD 的原始训练记录 | [runs/fd_simlpe_h36m/full_seed888](runs/fd_simlpe_h36m/full_seed888/)；训练快照在 source/，最佳权重由 best.json 指定，正式测试结果在 test_best.json |
| E1、E2、E3 的独立代码 | [三项实验目录](experiments/fd_validation_20261027_recovery01/trials/)；分别进入 extend50k、free_control35k、omega_history35k。各自的 workspace/ 是代码副本，workspace/runs/fd_simlpe_h36m/full_seed888/ 保存权重和结果 |
| 之前中断的批次 | experiments/fd_validation_20261027_090624/ 保留现场。上表三项的最终成绩来自 recovery01 |
| 最新角速度残差实验 | [独立工作区](experiments/fd_diagnosis_20261029_v2/trials/velocity_residual35k/workspace/)；其 runs/velocity_residual35k/ 保存权重、训练日志和测试输出。[代码差异](experiments/fd_diagnosis_20261029_v2/changes.diff) |
| 较早的 CMU 和 3DPW 工作 | 实验入口分别为 exps/baseline_amass/ 和 exps/baseline_pw3d/。早期 GCN、位置/速度/加速度三分支以及 H36M Concat/Gated 属于更早的研究路线，本次未核实其逐轮源码快照位置 |

## 最近对代码做了什么

完整 FD-siMLPe 保留 siMLPe 的 DCT、时序 MLP 和 IDCT，改变了输出的含义。模型从历史坐标提取骨方向与角速度，预测主动驱动，再结合阻尼和势能更新角速度。每一帧通过 SO(3) 旋转更新骨方向，按观测骨长和预测的骨架根节点位置重建坐标。

以下均为 seed 888。训练使用 S1、S6、S7、S8、S9，输入 50 帧、每次预测 10 帧，评估滚动生成 25 帧。每次更新累积 8 个大小为 32 的批次。用 S11 八个时点的平均 MPJPE 选权重，再在 S5 测试。正式指标沿用 legacy32_fill：预测 22 个关节，按原协议补回 32 关节后计分，每个动作 256 个窗口。

| 实验 | 做了什么 | S11 均值 mm ↓ | S5 80 / 400 / 1000 ms，单位 mm ↓ |
|---|---|---:|---|
| 完整 FD 35k | 原始动力学参照 | 54.9414 | 10.13 / 60.07 / 114.46 |
| E1 extend50k | 从完整 35k 检查点恢复优化器等状态，续训到 50k | 54.9349 | 10.14 / 60.30 / 114.91 |
| E2 free_control35k | 同时关闭阻尼和势能 | 59.2213 | 10.30 / 64.44 / 125.66 |
| E3 omega_history35k | 用最近 5 帧历史学习初始角速度修正 | 55.5540 | 10.12 / 59.98 / 114.09 |
| velocity_residual35k | 相对初始角速度直接预测残差，保留旋转更新和固定骨长，取消角加速度累积、阻尼、势能和原控制正则 | 56.1249 | 9.95 / 62.08 / 120.67 |

E1 的验证均值最低，但仅比原 FD 低约 0.0065 mm。最新简化模型在 80、160 ms 比完整 FD 略好，到 1000 ms 误差增加 6.21 mm。用户提供的纯 MLP 复现在 80、160、320、400 ms 分别为 9.6、21.7、46.4、57.3 mm，本轮四点均未超过它。完整八点可查 [E1–E3 对比](experiments/fd_validation_20261027_recovery01/comparison.txt) 和 [残差模型对比](experiments/fd_diagnosis_20261029_v2/comparison.txt)。

## 接下来如何降低误差

1. **优先验证骨方向监督。** 在 [S11 诊断记录](experiments/fd_diagnosis_20261029_v2/diagnostics/) 中，完整 FD 的 22 关节诊断均值为 60.31 mm。仅用真实未来骨方向替换预测方向后降到 29.88 mm，仅替换根位置后为 44.88 mm。这提示骨方向值得优先研究。这些使用未来真值的数字仅用于定位误差，不能当成正式成绩。
2. **下一轮只改损失项。** 从完整 FD 35k 的源码另建副本，按相同初始化从头训练 35k。对预测方向与真实单位骨方向计算 1 − cos(夹角)，仅在有效骨上取均值，再加到现有损失中。先用训练批次检查该项及梯度的尺度，记录并固定系数。与同种子的完整 FD 对照，可判断显式约束骨方向是否有帮助。
3. **若长期误差仍大，再独立验证滚动训练。** 当前训练监督前 10 帧，测试的第 11、21 帧要接收模型自己的预测。先在 S11 对比这两个边界前后的逐帧误差，再决定是否单独尝试连续预测两段并监督第二段。沿用 S11 八点均值选模型，同时记录短期与长期误差。对有改善的方案用多个种子复核，最后用 S5 报告冻结方案的结果。

新实验继续在 experiments/ 下建唯一目录，分别保存 workspace/、配置、训练日志、检查点、best.json 和 test_best.json。最近一轮结束时已核对 253 个原文件、39 个实验代码文件及 6 个启动与配置文件，哈希全部匹配。

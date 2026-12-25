# FD-siMLPe 动力学结构诊断 · 2026-11-07

S11 完整3840窗上，旧纯 siMLPe 的35k权重均值52.6912 mm，40k为53.1080 mm。选择35k后，S5八点均值63.7533 mm。本机完整FD对应54.6511及66.6123 mm。两者的同机S5差距为2.8590 mm。旧权重训练来源待确认。

G1 使用原始17条边和5个森林起点。S11历史中位骨长模板重建误差0.00002635 mm，末帧模板0.00003559 mm。近零骨段及无效 swing 计数均为0。geometry_reconstruction.csv 含每动作、每关节和长度偏差，history_reconstruction.png 显示22个关节。固定骨长足以重建这批真实历史。

I1 对每个历史只取得一组第一块10帧控制、根轨迹和参数，复用于1/2/4子步。在第10帧，1与2子步的XYZ平均差3.7534 mm，2与4子步差1.8553 mm。每帧先累计各子步的带符号能量残差，再取绝对值做样本均值，对应0.3642、0.1610、0.0757。该差值是两条预测轨迹之间的距离。正式精度收益仍须使用匹配训练设置验证。

I2 按原协议滚动25帧，输出每个动作、关节、时点及全样本均值。八个正式时点与已存 S11 结果最大差小于0.001 mm。400 ms 时根起点平均26.09 mm，手脚75.45 mm，投影驱动、势能项及阻尼项的平均模分别为1.572、0.122、1.647。力项均在对应积分更新前的预测状态上计算。未来方向和速度仅用于计算误差。冻结模型参数统计见 frozen_metadata.json。

跳过已有完整FD、free-control、50k续训、历史角速度、角速度残差、方向监督、骨链修正和真值替换实验。复用已有梯度记录及预检查日志。P2结构修改和后续种子取决于P1验证结果。

## P1 的三个独立工作区

各组 seed 888，35k 次 Adam 更新，32×8，原学习率计划，5k 一次 S11 验证。damping 和 potential 各144991个参数，d/κ/c 头全部分配和计算，关闭的贡献乘零，对应通道的任务梯度为零。Lie 为140946个参数，输出弧度增量。它共用坐标和速度损失，省去物理控制量正则；参数量和目标差异限制了因果解释。

仅增加梯度与力项日志，每500次更新记录一次，梯度取累积后值，力项取最后一个微批。每组 config.json、manifest.json、changes.diff 和 workspace 保存实际执行版本。直接 Lie 单独记录输出旋转增量分位数。沿用相同预算估算三组约30 GPU小时，其中完整FD历史耗时10.4小时，Lie的实际耗时待测。三组顺序运行。S5用于冻结方案后的报告。

```powershell
$env:PYTHONPATH = (Resolve-Path .runtime_fd).Path
foreach ($modeName in 'damping','potential','lie') {
    & E:/miniconda/envs/pdanet/python.exe -B experiments/fd_diagnosis_20261107/run_trial.py $modeName
    if ($LASTEXITCODE -ne 0) { break }
}
```

完成后从每组 best.json 读取 S11 最佳均值。报告 I=L11−L10−L01+L00，分别使用原机及本机完整FD计算，并注明D00来自原机。结构选择依靠S11。入围配置再配对复核seed 304和2026。冻结后在对应 trial/workspace 调用 exps/fd_simlpe_h36m/test.py --model-pth <最佳权重> --split test --output <独立S5结果路径>。

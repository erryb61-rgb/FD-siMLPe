# FD 与直接 Lie 的配对复验

2026-11-09。阶段 A、C1、D1 已执行，本轮只在 S11 计算模型选择与诊断指标。相对路径从项目根目录解析。样本表的每行同时记录两个模型的坐标与误差，共983040行。模型名为列前缀，checkpoint 哈希在 protocol_manifest.json。窗口编号包含源序列和重复抽样序号。sample_arrays.npz 保留所有样本级数组，gt 坐标为八时点全32关节，模型坐标为八时点预测22关节，动力学量和32关节误差为全部25帧。per_time 表速度单位为 mm/s。

## 运行

相同环境下从项目根目录执行下列命令。冻结清单和训练目录使用排他创建，复现时应使用独立的新归档目录。stage_b.py prepare 会为四组独立复制模型源码和配置，并做真实数据 CPU/GPU 前向、反向、25帧滚动一致性检查。正式训练入口由实际 train.py --help 核对。

```powershell
$env:PYTHONPATH=(Resolve-Path .runtime_fd).Path
$pythonExe='E:/miniconda/envs/pdanet/python.exe'
& $pythonExe -B tests/test_fd_h36m.py -v
& $pythonExe -B experiments/fd_next_20261109/paired.py
& $pythonExe -B experiments/fd_next_20261109/summarize_a.py
& $pythonExe -B experiments/fd_next_20261109/evidence.py
& $pythonExe -B experiments/fd_next_20261109/stage_b.py prepare
& $pythonExe -Bu experiments/fd_next_20261109/stage_b.py queue
```

## 状态与解释

阶段 A 见 results/A_findings.md。结果表中的正差为 FD−Lie。D1 固定原模型首次预测的10帧控制、根轨迹及参数，计算1、2、4子步，包含真实 legacy32 误差。逐时点原始批次计时为同步 CUDA 积分耗时，omega_peak 和约束误差峰值为各批次记录；D1_by_frame.csv 为等大小批次均值，绝对最大值应从 D1_batches.csv 计算。8子步为可选项，本轮沿用积分器支持的1/2/4。

阶段 B 训练分别为 seed 304 和 2026 的完整 FD 和直接 Lie，顺序写入独立目录。新种子对显式同步数据增强随机数起点，避免参数头初始化消耗随机数差异导致翻转序列不同；888沿用原有权重。与上批相比仅作数据随机流配对和诊断日志记录。每组每5000步保存权重并做S11验证。训练标准输出和错误输出见各 trial，运行状态以 queue_status.json、train.jsonl 和检查点为准。每完成一组自动更新 metrics_per_seed.csv、paired_per_seed.csv、compute_cost.csv 和 experiments_index.csv。

三对实验完成后，程序汇总配对差及逐时点符号、均值、标准差、极值和三种子的近似 t 区间。B_decision.json 为筛选提示，须结合长时变化幅度及分项结果审阅。冻结模型的1/2/4子步在第一段十帧的真值平均误差依次为26.095、26.307、26.558 mm。在现有证据下延后 D2 匹配训练。后续结构实验、三种子候选确认及最终 S5 测试等待决策门。

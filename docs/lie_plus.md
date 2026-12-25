# Lie-plus 实现与验收（2026-11-20）

状态：已实现、合成验收通过、旧 Lie S11 复核完成；新模型尚未正式训练，没有性能提升结论。原始 siMLPe、原 Lie 推理分支、数据和检查点未修改。

## 文件与流程

- 本项目文件夹中的 `lib/models/lie_plus.py`：分组投影、带 mask 的骨段图卷积、逐层交错、多假设运动学解码。
- 本项目文件夹中的 `lib/models/fd_simlpe.py`：注册 `lie_plus`，保留旧模式。
- 本项目文件夹中的 `lib/losses/fd_losses.py`：逐样本整段 WTA、胜出假设控制正则、默认均值速度损失、可选有界多样性损失。
- 本项目文件夹中的 `exps/fd_simlpe_h36m/evaluate.py`：沿用均值 XYZ 的标准评测，增加八时点假设方差，单位 m²。
- 本项目文件夹中的 `exps/fd_simlpe_h36m/train.py`：源码快照和哈希覆盖新增模型与 gcn 依赖。
- 本项目文件夹中的 `exps/fd_simlpe_h36m/prepare_lie_plus.py`：配置生成、实测参数对照；不启动训练。
- 本项目文件夹中的 `tests/test_lie_plus.py`：新模型验收。
- 本项目文件夹中的 `exps/fd_simlpe_h36m/configs/lie_plus/`：42 份独立配置（14 组×3 种子）、参数审计和环境。
- 本项目文件夹中的 `reports/lie_plus_20261120/`：修改前快照、测试日志、旧检查点 S11 复核。

```mermaid
flowchart TD
 H[历史 XYZ B×50×22×3] --> E[历史几何编码]
 E --> G[17 骨段：u 与 omega dt；6→12；前端残差 GCN]
 G --> D[DCT]
 E --> R[森林起点归一化与 DCT]
 D --> P[共享骨段投影 12→11]
 R --> Q[15→13 全局投影]
 P --> T[200 维；时间 MLP + 骨段空间混合，重复 48 次]
 Q --> T
 T --> O[输出 4×66；IDCT]
 O --> L[各假设 Kinematic-Lie 递推与固定骨长重建]
 L --> W[训练：位置 WTA]
 L --> M[评测：XYZ 均值]
```

输入为米制 `[B,50,22,3]`，`xyz_hypotheses` 为 `[B,4,H,22,3]`，`xyz` 为 `[B,H,22,3]`。aux 含各假设方向、角速度、控制量与逐时点坐标方差。原始历史长度模板通过 context 传递，10+10+5 分块滚动；下一块共享上一块均值预测历史，方差是块内条件方差，不宣称四条全程独立轨迹。

公式：omega(h)=P_u(omega(h-1)+delta_omega(h))；u(h)=Exp(0.04 omega(h))u(h-1)。严格采用文档 5.3 的累积角速度残差，不是每步 w0 加独立残差。substeps 不影响该路径。森林起点为末帧位置加尺度恢复后的网络位移。位置 WTA 对每个样本在整段 H 和所有关节上求均值后选赢家；不是逐关节或逐帧挑赢家。默认速度损失作用于 XYZ 均值，控制和控制差分正则作用于位置赢家。

## 与提示词的明确差异和限制

1. 204=17×12 未给全局根通道留空间。采用提示词允许的 200 维：17×11+13，全局通道单独投影；前端仍为 12 通道。不填充、不把特征通道当节点。
2. 新骨干放在独立模块，复用原 MLPblock，以 ModuleList 实现交错；不改原始 TransMLP。新增 MaskedGraph 继承现有 GraphConvolution，保持原 GCN 使用者行为。
3. 图权重限定在骨架邻接支持内，取非负值并在有效源节点上行归一化，避免原始带符号行和接近零。无效节点聚合前后清零。恒等邻接对照不跨节点传播，保留相同参数量，其邻接参数只学习节点本地增益。
4. 输出权重独立随机小初始化 gain=1e-5，以打破四头对称；旧 Lie 的 1e-8 初始化不变。默认多样性权重为 0，随机初始化不保证训练后不坍塌，须检查方差。
5. 每个假设保持有效边固定骨长，XYZ 均值不保证固定骨长；评估继续报告均值骨长误差。普通 FC/LN 不保证整网 SO(3) 等变。
6. 实测 Wide 66→200 增加 37,520 参数，并非提示词估计的 24k；全模型 215,212，比原 Lie 140,946 增加约 52.7%。不能据此宣称训练时间不变。
7. 前端/交错 GCN 消融同时需要分组表示，因此增加 grouped_only 对照，不能把相对原 Lie 的全部收益归因于图。全模型恒等邻接对照完全等参数；匹配 FC 宽度 194，有 215,396 参数（差 184，约 0.09%）。
8. 添加源码依赖使旧检查点的严格续训哈希与当前源不同；旧检查点推理仍可用，精确续训必须使用其原源码快照。新检查点覆盖全部新增参数与 Adam 状态。

## 可执行命令

从本项目代码根运行，使用安装了 torch、numpy、einops、easydict、scipy、six 的 Python 环境。当前验证环境为 Python 3.10.20、torch 2.1.0+cu121、CUDA 12.1、RTX 2080。此机器可在 PowerShell 中使用项目现有依赖：`$env:PYTHONPATH="$PWD\.runtime_fd;$PWD;$PWD\lib"`；解释器路径由运行者选择，不写入配置。

```sh
python -m unittest discover -s tests -v
python exps/fd_simlpe_h36m/prepare_lie_plus.py --output exps/fd_simlpe_h36m/configs/lie_plus_new
python -u exps/fd_simlpe_h36m/train.py --config exps/fd_simlpe_h36m/configs/lie_plus/full_seed304.json
python -u exps/fd_simlpe_h36m/train.py --config exps/fd_simlpe_h36m/configs/lie_plus/identity_seed304.json
python -u exps/fd_simlpe_h36m/train.py --config exps/fd_simlpe_h36m/configs/lie_plus/matched_fc_seed304.json
python -u exps/fd_simlpe_h36m/train.py --resume runs/lie_plus/full_seed304/model-iter-20000.pth --iterations 35000
```

训练可用 `--data-root`、`--device`、`--output-dir` 覆盖路径/设备；输出目录必须新建。种子 304/2026 初筛，再加 888；所有组统一 35k、batch32×8、50→10、滚动25。完整配置列出 S11 选模使用的训练超参。控制正则 0、1e-7、1e-6、1e-5 均有配置；不得在 S5 上选权重。

以下为 PowerShell 中读取实际 best.json 的正式测试命令，仅在方案冻结后执行一次，不固定使用 35000 步：

```powershell
$runDir = 'runs/lie_plus/full_seed304'
$bestFile = Get-Content "$runDir/best.json" -Raw | ConvertFrom-Json
python -u exps/fd_simlpe_h36m/test.py --model-pth "$runDir/$($bestFile.checkpoint)" --split test --output "$runDir/test_best.json"
```

选模复核将 `--split test` 改为 `--split validation`，输出另起文件名。原始外部 siMLPe 检查点使用既有 `--legacy-model-pth`；baseline 配置是本机重训对照，不能冒充论文结果。

## 验收记录

22 项 unittest 全部通过（日志见报告目录）：旧基线一致性；CPU 全深度 forward/backward；CUDA 全深度 48 个空间层梯度；几何数学、静止与大圆运动、水平约束、各假设骨长；mask 污染隔离；关闭分组/图层等价性；WTA 仅赢家位置梯度；默认均值速度损失下四头梯度；未来标签不影响推理；10+10+5 滚动；15 动作评测与八点方差输出；模型和优化器恢复后下一步逐元素一致。

旧 Lie 304 检查点重新运行 S11：八点 8.4974 / 17.9965 / 37.3250 / 46.3606 / 62.0645 / 75.2920 / 86.5925 / 94.6178 mm；精确均值及旧 best 对比见 baseline_comparison.json。该结果不是新模型成绩。

失败已修复：最初全模式测试因 66 维测试配置不足以容纳默认骨段分组而失败；已按隐藏维自动选择小配置每骨段宽度，正式配置显式指定 11。当前没有未解决的测试失败。

未运行：新模型正式 35k 训练、多种子完整消融、S5、真实训练性能收益、长期模式坍塌评估。PROJECT.md 既有流程要求实现/检查交付后确认正式训练，因此本次只执行验收与旧基线 S11 复核。

结果模板：每组记录 seed / S11 最优迭代 / 八点 MPJPE / 逐动作 / 方差 / 速度与骨长误差 / 参数 / 峰值显存 / 训练耗时 / 完整滚动延迟；三种子报告均值与标准差。数据未产生前保持空值，禁止用参数量或合成测试推测精度。

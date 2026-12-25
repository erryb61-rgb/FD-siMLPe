# FD-siMLPe 阶段全部训练总结报告

归档日期为 2026 年 11 月 14 日。范围覆盖 B 跨种子验证、C0/C1 协议与行为诊断、C2 随机性控制、C3 初始化候选筛选；B 阶段使用的两个历史种子 888 模型另作参考列出。此前更早的动力学消融属于背景，本报告不将其计入本阶段新增训练。

**本阶段完成 12 次新增训练，共 420,000 次参数更新。Lie 的跨种子精度优势未确认；C2 显示所测试组合中初始化影响较大；C3 的输入投影初始化候选平均改善只有 0.0035 mm，未晋级。完整 FD 继续作为后续最终对照。**

## 统一协议与完成状态

Human3.6M 训练主体 S1/S6/S7/S8/S9，S11 用于验证和选择检查点。25 Hz，历史 50 帧，训练预测 10 帧，评估滚动 10+10+5。每次训练 35,000 步，每 5,000 步验证与存档，微批次 32、累计 8 次。评估使用 legacy32_fill、15 动作各 256 窗口、动作与八时点等权平均 MPJPE，单位 mm。八时点为 80、160、320、400、560、720、880、1000 ms。

四个 B 阶段新增检查点的 480 个动作×时点指标在 C0 中复算，最大绝对差为 0 mm。后续沿用该验证实现与主体划分。所有新增训练正常完成，最佳检查点均在 35,000 步。本阶段未执行新的 S5 正式测试，当前结论均基于 S11。

## 全部新增训练清单

| 阶段 | 实验 | 更新步数 | 最佳 S11（mm） | 日志用时（小时） |
| --- | --- | --- | --- | --- |
| B | full_304 | 35000 | 55.179347 | 9.80 |
| B | lie_304 | 35000 | 53.593283 | 5.68 |
| B | full_2026 | 35000 | 55.065765 | 10.75 |
| B | lie_2026 | 35000 | 57.760960 | 5.83 |
| C2 | R1 | 35000 | 53.593283 | 5.77 |
| C2 | R4 | 35000 | 57.760960 | 6.87 |
| C2 | R2 | 35000 | 54.235311 | 5.74 |
| C2 | R3 | 35000 | 56.238041 | 5.82 |
| C3 | candidate_304 | 35000 | 55.156392 | 10.41 |
| C3 | candidate_2026 | 35000 | 55.023397 | 10.28 |
| C3 | fd_888 | 35000 | 54.929815 | 10.40 |
| C3 | candidate_888 | 35000 | 54.984634 | 10.41 |

新增训练日志累计用时 97.78 小时。B、C2、C3 分别为 32.06、24.20、41.51 小时。日志用时包含循环内验证及可能的暂停，属于墙钟用时，不应等同于纯 GPU 计算小时。重复使用基线不重复计费。

## B 跨种子验证

| 种子 | 完整 FD | Lie | FD−Lie | 来源 |
| --- | --- | --- | --- | --- |
| 888 | 54.651091 | 53.380137 | +1.270954 | 历史参考 |
| 304 | 55.179347 | 53.593283 | +1.586064 | 本阶段新增 |
| 2026 | 55.065765 | 57.760960 | -2.695195 | 本阶段新增 |

三种子平均配对差 +0.053941 mm，样本标准差 2.386029 mm。304 与 888 的 Lie 在八时点均领先，2026 在八时点均落后，结论为 B-ambiguous。历史 888 缺少 B 新训练中的模型构造后增强随机流重置，因此三种子汇总包含这一训练实现差异，严格后续配对应重训该基线。

## C0/C1 诊断

C0 锁定数据划分、窗口清单、评估脚本和权重哈希。C1 在前 5,000 步的 51 个训练日志点中发现，Lie 2026 有 49 个点的位置损失高于 Lie 304。逐动作最佳验证结果中，Lie 304 领先 13/15 动作，Lie 2026 仅领先 walkingdog。

序列级分析使用同一窗口清单，共有 61,440 行双模型配对误差。每动作仅两个原始录制片段，聚类重采样区间仅作描述。日志缺少逐步逐参数梯度，首次验证发生在 5k，具体失稳起点及因果机制仍未定位。

## C2 初始化与数据流交叉控制

| 试验 | 初始化种子 | 数据及增强种子 | 最佳 S11 |
| --- | --- | --- | --- |
| R1 | 304 | 304 | 53.593283 |
| R4 | 2026 | 2026 | 57.760960 |
| R2 | 304 | 2026 | 54.235311 |
| R3 | 2026 | 304 | 56.238041 |

R1、R4 在拆分 RNG 配置后的代码上重跑，七个检查点均通过历史指标复现门槛。固定数据流，将初始化 304 换为 2026，误差增加 2.645 / 3.526 mm；固定初始化，改用数据流 2026，增加 0.642 / 1.523 mm。交互差为 0.881 mm，说明两个因素的影响存在依赖。

该矩阵支持在所测试的两个初始化和两个数据流组合中，初始化影响较大。数据因素联合改变 shuffle 与增强，无法单独归因于其中一项。每格只有一次确定性训练，尚不足以推广为所有种子的总体规律或认定唯一原因。

## C3 单因素候选

本轮选择完整 FD 输入投影初始化作为探索因素，将 66×117 权重的非零奇异值均衡化并保留 Frobenius 范数。预检确认仅该张量改变，其他初始权重与 RNG 状态相同，参数量均为 144,991。C2 的证据来自 Lie，将其推广到完整 FD 输入层属于本轮检验假设。

| 种子 | 配对完整 FD | 候选 | FD−候选 |
| --- | --- | --- | --- |
| 304 | 55.179347 | 55.156392 | +0.022955 |
| 2026 | 55.065765 | 55.023397 | +0.042368 |
| 888 | 54.929815 | 54.984634 | -0.054819 |

三种子均值分别为 55.058309 与 55.054808 mm；平均改善 0.003501 mm，配对差样本标准差 0.051431 mm。虽有 2/3 种子改善，平均改善未达到预注册 0.5 mm 门槛，故 G2_no_go，未扩展至五种子。888 基线已按 B 规则重训，避免用历史 54.651 mm 进行不一致配对。

## 全部新增训练的八时点结果

| 阶段 | 实验 | 80 | 160 | 320 | 400 | 560 | 720 | 880 | 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | full_304 | 8.6672 | 18.7619 | 38.7586 | 47.9673 | 63.9537 | 77.4427 | 88.9179 | 96.9654 |
| B | lie_304 | 8.4974 | 17.9965 | 37.3250 | 46.3606 | 62.0645 | 75.2920 | 86.5925 | 94.6178 |
| B | full_2026 | 8.7303 | 18.7467 | 38.7298 | 47.9597 | 63.9648 | 77.0951 | 88.6260 | 96.6738 |
| B | lie_2026 | 9.8693 | 20.7860 | 41.5123 | 50.9703 | 67.5067 | 80.3941 | 91.5462 | 99.5028 |
| C2 | R1 | 8.4974 | 17.9965 | 37.3250 | 46.3606 | 62.0645 | 75.2920 | 86.5925 | 94.6178 |
| C2 | R4 | 9.8693 | 20.7860 | 41.5123 | 50.9703 | 67.5067 | 80.3941 | 91.5462 | 99.5028 |
| C2 | R2 | 8.5705 | 18.0884 | 37.7526 | 46.7809 | 62.8239 | 76.2658 | 87.7419 | 95.8583 |
| C2 | R3 | 9.9313 | 19.5609 | 39.7550 | 49.1011 | 65.4034 | 78.5792 | 89.8918 | 97.6816 |
| C3 | candidate_304 | 8.7088 | 18.7397 | 38.7349 | 47.9059 | 63.7758 | 77.2239 | 89.0619 | 97.1002 |
| C3 | candidate_2026 | 8.7225 | 18.8021 | 38.6122 | 47.8375 | 64.0311 | 77.1825 | 88.5309 | 96.4684 |
| C3 | fd_888 | 8.7046 | 18.7101 | 38.4354 | 47.5263 | 63.4652 | 77.1123 | 88.6057 | 96.8788 |
| C3 | candidate_888 | 8.8227 | 18.9368 | 38.7888 | 47.8096 | 63.6527 | 76.8752 | 88.3838 | 96.6074 |

## 每 5,000 步的 S11 轨迹

| 阶段 | 实验 | 5k | 10k | 15k | 20k | 25k | 30k | 35k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B | full_304 | 60.3984 | 57.1114 | 56.5699 | 55.9419 | 55.8599 | 55.7094 | 55.1793 |
| B | lie_304 | 58.4382 | 56.0239 | 55.3345 | 54.8650 | 53.7205 | 54.2140 | 53.5933 |
| B | full_2026 | 59.0535 | 57.1661 | 56.1536 | 56.3705 | 55.9308 | 55.5323 | 55.0658 |
| B | lie_2026 | 63.8655 | 62.3486 | 60.0644 | 60.5113 | 59.4667 | 58.6621 | 57.7610 |
| C2 | R1 | 58.4382 | 56.0239 | 55.3345 | 54.8650 | 53.7205 | 54.2140 | 53.5933 |
| C2 | R4 | 63.8655 | 62.3486 | 60.0644 | 60.5113 | 59.4667 | 58.6621 | 57.7610 |
| C2 | R2 | 58.9358 | 56.0633 | 54.9910 | 55.5164 | 54.8709 | 54.7279 | 54.2353 |
| C2 | R3 | 69.3810 | 63.3450 | 59.2996 | 58.6163 | 57.8800 | 58.3981 | 56.2380 |
| C3 | candidate_304 | 59.0516 | 57.1531 | 57.0580 | 56.0420 | 55.3917 | 55.9681 | 55.1564 |
| C3 | candidate_2026 | 58.7103 | 57.8902 | 56.4378 | 56.1832 | 56.5141 | 55.8885 | 55.0234 |
| C3 | fd_888 | 58.5235 | 57.0734 | 56.4715 | 56.1377 | 56.3990 | 55.5877 | 54.9298 |
| C3 | candidate_888 | 57.7155 | 56.8840 | 56.6931 | 56.0312 | 56.5457 | 55.8776 | 54.9846 |

全部最佳检查点位于预算终点，尚不能宣称充分收敛。当前结论限定为统一 35k 预算；若另开延长预算实验，需预先对参与比较的模型统一规定。

## 全部新增训练的逐动作八时点均值

### B

| 动作 | full_2026 | full_304 | lie_2026 | lie_304 |
| --- | --- | --- | --- | --- |
| directions | 47.6136 | 47.2687 | 48.3624 | 45.6778 |
| discussion | 65.3141 | 65.3209 | 69.2750 | 64.5580 |
| eating | 50.4894 | 50.1420 | 53.1504 | 49.2773 |
| greeting | 70.7170 | 70.5928 | 73.1879 | 68.1895 |
| phoning | 39.2499 | 39.0057 | 41.2117 | 37.8727 |
| posing | 56.1825 | 56.4597 | 57.8710 | 57.0295 |
| purchases | 62.7810 | 64.2128 | 65.6865 | 63.6421 |
| sitting | 40.7585 | 40.7934 | 44.3687 | 39.3961 |
| sittingdown | 64.2659 | 63.6461 | 67.2751 | 63.5570 |
| smoking | 43.3092 | 43.5804 | 47.7538 | 42.9805 |
| takingphoto | 69.6897 | 69.0134 | 74.8931 | 68.9278 |
| waiting | 54.3414 | 54.9633 | 55.1416 | 53.0173 |
| walking | 42.5608 | 42.7138 | 47.2187 | 35.0513 |
| walkingdog | 77.6108 | 77.6606 | 75.2122 | 78.6055 |
| walkingtogether | 41.1027 | 42.3167 | 45.8062 | 36.1167 |

### C2

| 动作 | R1 | R2 | R3 | R4 |
| --- | --- | --- | --- | --- |
| directions | 45.6778 | 47.7136 | 48.3989 | 48.3624 |
| discussion | 64.5580 | 63.6805 | 67.6889 | 69.2750 |
| eating | 49.2773 | 49.6061 | 51.6879 | 53.1504 |
| greeting | 68.1895 | 68.3210 | 71.5703 | 73.1879 |
| phoning | 37.8727 | 38.2740 | 40.1268 | 41.2117 |
| posing | 57.0295 | 56.1548 | 57.6316 | 57.8710 |
| purchases | 63.6421 | 63.5022 | 66.6924 | 65.6865 |
| sitting | 39.3961 | 39.8749 | 41.9680 | 44.3687 |
| sittingdown | 63.5570 | 63.6113 | 65.5218 | 67.2751 |
| smoking | 42.9805 | 43.7525 | 46.9774 | 47.7538 |
| takingphoto | 68.9278 | 70.6905 | 72.7398 | 74.8931 |
| waiting | 53.0173 | 54.3109 | 54.2753 | 55.1416 |
| walking | 35.0513 | 37.0783 | 41.3794 | 47.2187 |
| walkingdog | 78.6055 | 78.7933 | 75.3983 | 75.2122 |
| walkingtogether | 36.1167 | 38.1657 | 41.5137 | 45.8062 |

### C3

| 动作 | candidate_2026 | candidate_304 | candidate_888 | fd_888 |
| --- | --- | --- | --- | --- |
| directions | 48.1232 | 47.4857 | 46.8490 | 47.9740 |
| discussion | 65.0786 | 65.5611 | 65.8726 | 65.7133 |
| eating | 50.1375 | 50.1855 | 50.3794 | 50.2669 |
| greeting | 70.1660 | 70.3100 | 70.7046 | 70.6411 |
| phoning | 39.3739 | 39.4305 | 39.2840 | 39.5517 |
| posing | 57.0000 | 56.7701 | 56.5174 | 56.1274 |
| purchases | 63.1085 | 64.5896 | 63.3789 | 63.5594 |
| sitting | 40.3949 | 40.5398 | 40.1263 | 40.3750 |
| sittingdown | 63.7604 | 63.9321 | 63.5580 | 64.0182 |
| smoking | 43.9776 | 43.5755 | 43.9700 | 43.7017 |
| takingphoto | 69.7344 | 70.0573 | 69.7729 | 69.4711 |
| waiting | 52.9519 | 53.8775 | 54.0887 | 54.0853 |
| walking | 42.8368 | 43.0638 | 41.8310 | 42.1531 |
| walkingdog | 76.8430 | 76.2800 | 76.9505 | 75.3851 |
| walkingtogether | 41.8642 | 41.6875 | 41.4861 | 40.9240 |

## 当前研究结论与后续

本阶段建立了可复算的 S11 对照和随机性控制证据，完整 FD 在已测试种子下表现较稳定。Lie 的效率优势可作为单独研究结果，但其精度优势尚未跨种子成立。输入投影初始化候选未达到预注册精度门槛，失败结果应完整保留。

S5 正式测试仍待完成模型兼容性核对、清单和检查点冻结。应按路径 A 统一测试冻结的完整 FD、Lie 效率对照及同协议 siMLPe 参照，报告全部种子和动作。当前没有本阶段 S5 结果可用于声称超过论文。

## 归档索引

- [最新执行方案](../../FD-siMLPe_S11到S5分阶段验证与改进方案_20261111.md)
- [B 完整训练日志](../fd_next_20261109/FD-siMLPe_B阶段完整训练日志_20261111.md)
- [C0 协议锁定](protocol/C0_protocol_lock.md)
- [C1 早期训练诊断](diagnostics/C1_early_training_audit.md)
- [C1 配对序列结果](diagnostics/C1_sequence_paired_errors.csv)
- [C2 四格结果与权重哈希](C2_rng_factorial/results.csv)
- [C2 因素差值](C2_rng_factorial/contrasts.json)
- [C3 详细报告](C3_candidate_multiseed/FD-siMLPe_C3训练总结报告_20261114.md)
- [C3 权重路径与 SHA256](C3_candidate_multiseed/G2_cost.csv)
- B full_304：[源码](../fd_next_20261109/trials/B_full_304/workspace/runs/full/source/) · [配置](../fd_next_20261109/trials/B_full_304/workspace/runs/full/config.json) · [逐步日志](../fd_next_20261109/trials/B_full_304/workspace/runs/full/train.jsonl) · [最佳检查点](../fd_next_20261109/trials/B_full_304/workspace/runs/full/best.json)
- B lie_304：[源码](../fd_next_20261109/trials/B_lie_304/workspace/runs/lie/source/) · [配置](../fd_next_20261109/trials/B_lie_304/workspace/runs/lie/config.json) · [逐步日志](../fd_next_20261109/trials/B_lie_304/workspace/runs/lie/train.jsonl) · [最佳检查点](../fd_next_20261109/trials/B_lie_304/workspace/runs/lie/best.json)
- B full_2026：[源码](../fd_next_20261109/trials/B_full_2026/workspace/runs/full/source/) · [配置](../fd_next_20261109/trials/B_full_2026/workspace/runs/full/config.json) · [逐步日志](../fd_next_20261109/trials/B_full_2026/workspace/runs/full/train.jsonl) · [最佳检查点](../fd_next_20261109/trials/B_full_2026/workspace/runs/full/best.json)
- B lie_2026：[源码](../fd_next_20261109/trials/B_lie_2026/workspace/runs/lie/source/) · [配置](../fd_next_20261109/trials/B_lie_2026/workspace/runs/lie/config.json) · [逐步日志](../fd_next_20261109/trials/B_lie_2026/workspace/runs/lie/train.jsonl) · [最佳检查点](../fd_next_20261109/trials/B_lie_2026/workspace/runs/lie/best.json)
- C2 R1：[源码](C2_rng_factorial/R1/workspace/runs/lie/source/) · [配置](C2_rng_factorial/R1/workspace/runs/lie/config.json) · [逐步日志](C2_rng_factorial/R1/workspace/runs/lie/train.jsonl) · [最佳检查点](C2_rng_factorial/R1/workspace/runs/lie/best.json)
- C2 R4：[源码](C2_rng_factorial/R4/workspace/runs/lie/source/) · [配置](C2_rng_factorial/R4/workspace/runs/lie/config.json) · [逐步日志](C2_rng_factorial/R4/workspace/runs/lie/train.jsonl) · [最佳检查点](C2_rng_factorial/R4/workspace/runs/lie/best.json)
- C2 R2：[源码](C2_rng_factorial/R2/workspace/runs/lie/source/) · [配置](C2_rng_factorial/R2/workspace/runs/lie/config.json) · [逐步日志](C2_rng_factorial/R2/workspace/runs/lie/train.jsonl) · [最佳检查点](C2_rng_factorial/R2/workspace/runs/lie/best.json)
- C2 R3：[源码](C2_rng_factorial/R3/workspace/runs/lie/source/) · [配置](C2_rng_factorial/R3/workspace/runs/lie/config.json) · [逐步日志](C2_rng_factorial/R3/workspace/runs/lie/train.jsonl) · [最佳检查点](C2_rng_factorial/R3/workspace/runs/lie/best.json)
- C3 candidate_304：[源码](C3_candidate_multiseed/candidate_304/workspace/runs/full/source/) · [配置](C3_candidate_multiseed/candidate_304/workspace/runs/full/config.json) · [逐步日志](C3_candidate_multiseed/candidate_304/workspace/runs/full/train.jsonl) · [最佳检查点](C3_candidate_multiseed/candidate_304/workspace/runs/full/best.json)
- C3 candidate_2026：[源码](C3_candidate_multiseed/candidate_2026/workspace/runs/full/source/) · [配置](C3_candidate_multiseed/candidate_2026/workspace/runs/full/config.json) · [逐步日志](C3_candidate_multiseed/candidate_2026/workspace/runs/full/train.jsonl) · [最佳检查点](C3_candidate_multiseed/candidate_2026/workspace/runs/full/best.json)
- C3 fd_888：[源码](C3_candidate_multiseed/fd_888/workspace/runs/full/source/) · [配置](C3_candidate_multiseed/fd_888/workspace/runs/full/config.json) · [逐步日志](C3_candidate_multiseed/fd_888/workspace/runs/full/train.jsonl) · [最佳检查点](C3_candidate_multiseed/fd_888/workspace/runs/full/best.json)
- C3 candidate_888：[源码](C3_candidate_multiseed/candidate_888/workspace/runs/full/source/) · [配置](C3_candidate_multiseed/candidate_888/workspace/runs/full/config.json) · [逐步日志](C3_candidate_multiseed/candidate_888/workspace/runs/full/train.jsonl) · [最佳检查点](C3_candidate_multiseed/candidate_888/workspace/runs/full/best.json)
# H36M 协议核对 · 2026-11-07

证据路径相对项目根目录。基线用本机保存的两组旧权重做同评分器复评。完整 FD 使用 11 月 3 日批次中的 full_control35k。

| 项目 | 判断 | 依据 |
|---|---|---|
| 坐标单位 | 一致 | lib/datasets/fd_h36m.py:41 从 FK 毫米除以 1000。原训练集 lib/datasets/h36m.py 的 __getitem__ 同样输出米。exps/fd_simlpe_h36m/evaluate.py:36 将欧氏误差乘以 1000。角速度和控制量分别为 rad/s 和 rad/s²。 |
| 采样、步长 | 一致 | lib/datasets/h36m_eval.py:92 隔帧取样，FD 直接复用该预处理。fps=25，dt=0.04。 |
| 人员与采样窗口 | 一致（本机复评） | lib/datasets/fd_h36m.py 的 SPLITS、find_indices_256。S11 和 S5 各 15 动作 × 256 窗口。训练 S1/S6/S7/S8/S9。 |
| 历史、预测长度 | 一致 | input_length=50，output_length=10。lib/models/fd_simlpe.py:148 按 10+10+5 滚动。旧模型逐块给出 XYZ 位移。直接 50→25 属于单独协议，本批无此训练成绩。 |
| 关节及指标 | 一致 | exps/fd_simlpe_h36m/evaluate.py:33 预测22关节，复制6个对应关节，在32关节上计分。FRAMES 为零起点索引 1/3/7/9/13/17/21/24。原 test.py 的评分函数已有同输入回归测试。selected22、全时域均值与单帧正式指标分列。 |
| 根运动 | 一致（输入与最终坐标系） | lib/datasets/h36m_eval.py:86 将全局平移及根旋转置零。FD 的5个森林起点是预处理坐标中的可观测关节，其位移由网络输出并还原至该坐标系。 |
| 历史信息 | 一致（无未来标签） | lib/geometry/motion_codec.py 的 context 保存最初50帧的有效边、骨长、原点及尺度。lib/models/fd_simlpe.py:154 逐块复用 context，后续起点、角速度和动力学参数根据含模型预测的历史重新计算。文档若要求 d/κ/c 整个25帧均取最初数值，则该要求与既有逐块模型不同。 |
| DCT 和末帧残差 | 与各模式契约一致 | 原 train.py:83、88、91 在外部变换和加末帧。FD wrapper 的 ControlSiMLPe.forward 内置变换；fd_simlpe.py:102 仅 baseline 加末帧 XYZ。full 在第139行重建。训练器直接传入历史坐标。 |
| 检查点选择 | 本次一致；旧训练历史未确认 | FD train.py:94 以 S11 八点平均选模。本次在可得的35k、40k纯模型权重中按同规则选35k，再评 S5。原训练入口调用 test，旧权重文件未提供训练日志和完整候选集。 |
| 架构、训练来源 | 同机评测已完成；同机从头训练未确认 | 两个权重各196个参数张量，仅将 motion_transformer.transformer. 前缀映射为 motion_mlp.mlps.；严格加载48层主干。训练环境、seed及权重发布来源未获佐证。 |
| D00/D11 | 主要训练配置一致；环境有差别 | reused_runs.json 留存配置与哈希。旧 D00 与旧 D11 主要因素为 mode；本机 D11 与旧组 GPU/PyTorch 不同。两种 D11 的 S11 均值都应列入敏感性分析，缺少同机器 D00 的局限须保留。 |
| 方向监督、骨链及速度残差 | 已核实并跳过 | fd_direction_20261102 的 fd_losses.py 在原损失上加掩码余弦项；fd_chain_20261103 的 changes.diff 加入控制修正；velocity_residual35k 同时改变输出单位、积分及正则。三个配置分别存档。 |

论文参照为 [siMLPe 表1](https://arxiv.org/html/2207.01567v3)，八点算术均值约 63.99 mm，为论文公布的舍入值计算所得。正式程序参照为 [作者评测入口](https://github.com/dulucas/siMLPe/blob/main/exps/baseline_h36m/test.py)。

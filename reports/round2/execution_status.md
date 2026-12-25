# 第二轮执行记录

执行依据：本目录 execution_spec.md（用户提供的跨机器执行文档）。

## 已完成

- 实现梯度裁剪、warmup、前端 GCN 开关、soft WTA、骨长反馈投影、可学习先验衰减；主干 GCN 关闭及 D2 接口已有实现，补齐兼容处理。
- 实际模型逻辑在 lib/models/lie_plus.py，因此在该文件实现相关开关，没有重复创建另一套 InterleavedTransMLP。
- 用户已明确同意修正 soft WTA 的维度与额外除以头数的问题；采用 softmin 加权误差求和、batch 平均，速度项使用加权姿态。hard 默认行为保留。
- τ 初始值为 1000 秒，步数从 1 开始、每块重新计数，按文档 exp(-t*dt/τ) 实现。
- 生成全部 16 个配置（文档标题写 12，但实际清单和执行要求均为 16）。
- 默认无限裁剪阈值在严格 JSON 中写为字符串 Infinity，使用时转回 float；避免原有 allow_nan=False 导致保存失败。
- 全部 24 项测试通过，见 tests.log。

## 零训练诊断

- D0：四组失败日志摘要见 d0_summary.json。逐层 seed304 的已记录梯度峰值在 1300 步（12.01）；其余三组峰值在 100–200 步（18.92–34.44）。没有观察到文档举例的 >1000 梯度，也不能从每 100 步采样的日志排除漏掉的尖峰。结果支持早期异常线索，不能认定学习率或 WTA 是已确定根因。
- D2：健康全集成 seed2026 的 25 帧残差总体下降，从约 0.317 到 0.075，中间有块边界波动，不满足“随帧单调增大”的预设信号；这也不能单独排除先验问题。
- 骨长投影：使用 runs/lie_plus/full_seed2026/model-iter-35000.pth，对照结果在 lieplus2026_off.json、lieplus2026_on.json。打印的八点误差一致，完整精度差异见 diagnostic_comparison.json。未观察到有实际意义的收益。
- 本地 runs/fd_simlpe_h36m/full_seed888 是旧 mode=full，不是 lie_plus 全集成；初次试跑发现后未将其作为对照结果，正式诊断改用上述正确 checkpoint。

## 已提交训练队列

- 本机只有 1 张 RTX 2080，8GB 显存，按文档允许降低 workers 分批：全部任务 GPU=0，workers=1。
- Python：E:/miniconda/envs/pdanet/python.exe，PyTorch 2.1.0+cu121；额外依赖放在项目 .round2_deps，未替换系统环境。
- 启动入口：exps/fd_simlpe_h36m/start_round2.ps1。
- 调度 PID：见 scheduler.pid；调度日志：scheduler.stdout.log、scheduler.stderr.log；各任务日志：项目 logs/ 下对应名称。
- 每组 35000 步，S11 选择 best，训练完成后立即测 S5；未改变文档的测试规则。
- 尽管零训练诊断未命中，仍按文档第 8 节将方案 3、5 保留在 16 组中。
- bone_reproject 只改变 rollout 反馈。当前单块训练本身不使用 rollout，因此该开关不改变每次训练的损失与更新，但会参与 S11 评测、选模和 S5 测试；不将其描述为训练稳定化。
- AMASS 预训练不在本批队列；骨架适配和预训练尚未实施。

## 验收状态

训练已提交，最终 best.json / test.json 尚未齐备。不得把本记录视为 16 组实验完成或任何方案收益已确认。

## 2026-11-27 并发调整
用户要求恢复并行。已停止旧调度器 PID 12084，保留训练子进程 PID 25300；新调度器见 parallel.pid。采用 3 个总任务槽，现有训练及其 S5 测试占一个槽，其余 14 组排队共享另两个槽，现有任务结束后自动释放第三槽。日志改为 parallel.stdout.log / parallel.stderr.log。入口为 reports/round2/parallel_recovery.py，不要再次运行旧启动脚本。

## 2026-11-27 调整为六组并行
按用户明确要求，调度并发改为 6。保留三个训练子进程 25300、11840、45444，替换调度器，新 PID 见 parallel.pid。日志为 parallel6.stdout.log / parallel6.stderr.log。调度器接管已有运行的完成后测试，其余任务自动补位。

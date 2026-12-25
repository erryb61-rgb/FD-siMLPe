# 组合实验执行记录

日期：2026-11-30。依据：本目录 execution_spec.md。

- 四组：combo_seed304、combo_seed2026、combo_seed888、t1_seed888。
- 配置逐项对照文件完整 JSON 检查通过；对照组仅将 wta_mode 改回 hard。
- 四组完整模型均通过前向、损失反传及可学习 τ 梯度有限性检查。
- 保留第二轮模型代码，包括规范 softmin 加权损失；不改变模型结构。
- 本机一张 RTX 2080，队列 GPU 编号统一映射到 0；workers=4，四组同时训练。
- 每组 35000 步，每 5000 步 S11 验证选 best；各组训练完成即自动测试 S5，不等待其余组。
- 无限裁剪、无 warmup、学习率 3e-4、τ 初值 1000、四头、前端及逐层主干 GCN 均按文件保留。
- Python：E:/miniconda/envs/pdanet/python.exe；PYTHONPATH 指向项目 .round2_deps。
- 调度 PID 见 scheduler.pid；调度日志 scheduler.stdout.log / scheduler.stderr.log。
- 逐组日志在项目 logs/ 下；结果在 runs/combo/ 下各组的 best.json、test.json。

状态：已提交训练，尚未完成，65.5–65.7 mm 仅为方案预期，不是已验证结果。

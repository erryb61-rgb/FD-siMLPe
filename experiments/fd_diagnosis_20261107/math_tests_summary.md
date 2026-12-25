# 数学与实现测试

复用 runs/fd_checks/unit_tests.log 的13项通过记录，以及11月7日对当前源码的13项通过复核。当前完整FD的两份训练快照各有19份核心源码已与本机校验一致。

tests/test_fd_h36m.py 覆盖双精度 SO(3) 正交、行列式、Exp/Log 及小角梯度；单精度 swing 的零长度、平行及反向边界；原生 FK 森林重建；解析势梯度及连续能量恒等式；静止、恒角速度、耗散和外驱动；合成 1/2/4 子步细化；各模式反传及 full 参数头梯度；滚动模板及未来标签独立性；原版基线、评分器、梯度累积与断点恢复。

本次另以 S1 真实数据对 damping、potential、lie 的独立存档分别执行了前向、反向、模式开关和诊断日志写入检查，优化器更新数为0。记录在各 trial 的 preflight 下。合成测试与训练后真实权重的子步比较分别报告。

复核命令在项目根目录运行。

```powershell
$env:PYTHONPATH = (Resolve-Path .runtime_fd).Path
& E:/miniconda/envs/pdanet/python.exe -B tests/test_fd_h36m.py -v
& E:/miniconda/envs/pdanet/python.exe -B experiments/fd_diagnosis_20261107/diagnose.py
```

# 长时误差改进执行记录

2026-12-06。执行依据：execution_spec.md。

前提：dual三组35000步checkpoint和test.json齐全；模型、T1、训练/评测/调度入口及数据已核对。

## 开关与实现

- hypothesis_aggregate：默认mean，仅eval时可选median；用稳定排序取下中位数，与文档torch.median值相同，规避CUDA deterministic模式不支持median索引输出的问题。
- rollout_bone_reproject：复用已有保方向、保根位置的骨长重建，从原始context读取骨长；不使用预测历史重新估计模板。
- rollout_train/train_target_length/train_segments/scheduled_sampling_p_end：25帧，10+10+5，p=min(1,iteration/30000)，每个续接边界按batch抽一次随机选择；全程跨段反传，不detach。
- 文档示例仅将最后5帧branch_hypotheses传给25帧target会报维度错误。实现改为三个段的分支假设沿时间拼接，保持完整25帧辅助hard WTA，并传递fusion_weight。
- long_horizon_alpha：方案1为1，位置损失前10/中10/后5帧权重1/2/3，按全部25帧mean，不按权重和归一化；速度等权。
- prior_lambda_min：默认0，方案2固定0.3，按文档仿射形式加入两个分支递推；不增加checkpoint参数。
- 为满足单张8GB卡六组并行，滚动训练使用非重入激活检查点，重算段内激活；保持完整计算图、batch32、梯度累积8、随机选择及损失不变。

## 验证

26项测试通过（tests.log），含激活检查点与无检查点输出/梯度一致性、训练期median旁路、25帧假设对齐、1/2/3位置权重。
完整48层batch32滚动CUDA反传通过；激活检查点前峰值约2999MiB，后约1024MiB（张量allocated，不含进程上下文）。

## 方案5重测

三组均成功，文件：runs/longhorizon/s5_median_reproj_seed{304,2026,888}.json。
对照：retest_comparison.json。
原均值→重测：304 65.4655→66.8174；2026 65.2895→65.6893；888 65.1556→66.1788。
三个种子均无收益，304/888的80ms退化超过0.3mm。不将median加入后续配置；按文档第2节原脚本生成六组，默认mean，方案1保持rollout骨长投影。

## 六组训练

- s1_rollout_seed304/2026/888：滚动训练。
- s2_lambdamin_seed304/2026/888：固定λ_min=0.3。
- workers=6，共享GPU0；每组35000步，S11选模，完成即自动S5测试。
- 调度PID：scheduler.pid；日志：scheduler.stdout.log、scheduler.stderr.log；逐组日志在项目logs/。
- 当前仅启动，最终六组test.json尚未齐全，不能声称完成验收。完成后应比较各种子原dual的80/160及560/720/880/1000ms，重点880/1000ms。

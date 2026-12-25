# 直接25帧执行记录

日期：2026-12-08。依据：execution_spec.md。

- 已按用户要求停止旧longhorizon调度器及三组s1_rollout训练，保留所有检查点和日志，状态标为stopped_by_user。三组λ_min已完成，不受影响。
- 从文档原脚本生成6份配置，dual25/simlpe25各304、2026、888。
- 所有新配置output_length=25。dual25宽204，baseline纯MLP宽66，均48层、35000步、batch32、累积8。没有rollout_train、long_horizon_alpha或prior_lambda_min改动，沿用默认mean聚合。
- 单次训练前向显式传horizon=config['output_length']；数据目标长度随output_length设为25。
- rollout未修改；实测25帧评测只调用模型一次，不再10+10+5续接。
- 26项回归测试通过；完整48层dual25及simlpe25在CUDA、batch32下前向、反向和单次25帧rollout检查通过。
- 使用原run_parallel.py，workers=6，六组共享GPU0并行。
- 每组35000步，S11每5000步选best，训练结束立即用best测S5并生成八点test.json。
- PID见scheduler.pid；日志scheduler.stdout.log / scheduler.stderr.log及项目logs/dual25_seed*.log、simlpe25_seed*.log。
- 结果目录runs/direct25。后续重点比较880ms、1000ms及dual25/simlpe25三种子八点平均，旧滚动数字仅作跨协议参考。

当前状态：已提交训练，最终结果尚未生成。本记录不将文档关于论文协议或预期收益的说法视为已经核实的实验结论。

"""Build C3 summary directly from archived S11 results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
C=Path(__file__).resolve().parent
pairs=pd.read_csv(C/"G2_pairs.csv")
cost=pd.read_csv(C/"G2_cost.csv")
actions=pd.read_csv(C/"G2_actions.csv")
lines=[]
def add(s=""):lines.append(s)
def table(headers,rows):
    add("| "+" | ".join(headers)+" |")
    add("| "+" | ".join(["---"]*len(headers))+" |")
    for row in rows:add("| "+" | ".join(map(str,row))+" |")
    add()
def read(p):return json.loads(p.read_text(encoding="utf8"))
add("# FD-siMLPe C3 训练总结报告")
add()
add("归档日期为 2026 年 11 月 14 日。本轮四次新增训练于 11 月 12 日启动、11 月 14 日 04:14 完成，每次 35,000 步。")
add()
add("**输入投影初始化改动未通过三种子筛选。** 候选相对完整 FD 的平均改善仅为 0.003501 mm，低于预注册的 0.5 mm 门槛。队列以 G2_no_go 正常结束，未触发五种子扩展。当前适合保留完整 FD 作为最终参照。")
add()
add("## 实验依据与实施范围")
add()
add("C2 的 Lie 对照显示，在固定数据流时更换初始化，S11 误差增加约 2.645–3.526 mm；固定初始化更换数据流时增加约 0.642–1.523 mm。它支持进一步检验初始化因素，但尚未定位具体层。本轮将该线索推广到完整 FD，并选择输入投影作为一个可单独改变的因素，属于探索性机制假设。")
add()
add("唯一改动为初始输入投影 W（66×117）的奇异值均衡化。对 W 做薄 SVD，使用 (||W||F/√66) U Vᵀ 初始化。预检确认仅该权重张量改变，其他初始权重与随机数状态匹配，参数量均为 144,991。")
add()
add("训练主体为 S1/S6/S7/S8/S9，验证主体为 S11。输入 50 帧，输出 10 帧，25 Hz，滚动预测 25 帧。每 5,000 步验证，按 S11 八时点、15 动作等权平均 MPJPE 选最佳；每动作 256 个窗口，使用 legacy32_fill。全部六个配对模型的最佳检查点均为第 35,000 步。")
add()
add("基线 304/2026 复用 B 阶段归档；基线 888 在本轮按 B 的增强随机流重置规则重新训练。其结果应与本轮候选配对，历史 888 的 54.651 mm 不纳入本轮配对。")
add()
add("## 最佳检查点结果")
add()
add("改善幅度定义为完整 FD 减候选，正值表示候选误差更低。单位为 mm。")
add()
table(["种子","完整 FD","候选","改善幅度"],[[int(r.seed),f"{r.fd:.6f}",f"{r.candidate:.6f}",f"{r.delta:+.6f}"] for r in pairs.itertuples()]+[["三种子均值",f"{pairs.fd.mean():.6f}",f"{pairs.candidate.mean():.6f}",f"{pairs.delta.mean():+.6f}"]])
add(f"配对差样本标准差为 {pairs.delta.std():.6f} mm。2/3 种子改善，最差种子退步 0.054819 mm。平均改善约为基线误差的 {100*pairs.delta.mean()/pairs.fd.mean():.4f}%。三种子数量有限，结果不足以证明总体等效；本轮能确定的是该候选未达到既定工程晋级门槛。")
add()
add("## 八个预测时点")
add()
table(["预测时点（ms）","304 改善","2026 改善","888 改善","三种子平均改善"],[[k]+[f"{v:+.4f}" for v in pairs[k]]+[f"{pairs[k].mean():+.4f}"] for k in ("80","160","320","400","560","720","880","1000")])
add("候选在各时点的收益方向混合。平均数接近零包含了部分时点改善与部分时点退步，不能据此宣称所有预测时长均受益。")
add()
add("## 逐动作结果")
add()
a=actions.groupby(["seed","model","action"]).mpjpe_mm.mean().unstack("model")
a["delta"]=a.fd-a.candidate
a=a.delta.unstack("seed")[[304,2026,888]]
table(["动作","304 改善","2026 改善","888 改善","三种子平均改善"],[[idx]+[f"{v:+.4f}" for v in row]+[f"{row.mean():+.4f}"] for idx,row in a.iterrows()])
add("动作表先对八时点等权平均；完整逐时点、逐动作结果保存在 G2_actions.csv。")
add()
add("## 训练过程")
add()
rows=[]
for step in range(5000,35001,5000):
    row=[step]
    for seed in (304,2026,888):
        vals=[]
        for model in ("fd","candidate"):
            cp=cost[(cost.seed==seed)&(cost.model==model)].iloc[0].checkpoint
            vals.append(np.mean(read(Path(cp).parent/f"validation-{step}.json")["mpjpe_mm"]))
        row.append(f"{vals[0]-vals[1]:+.4f}")
    rows.append(row)
table(["训练步数","304 同步数改善","2026 同步数改善","888 同步数改善"],rows)
add("种子 304 在 5,000 步领先约 1.347 mm，35,000 步仅领先约 0.023 mm，早期优势明显收窄。所有最佳检查点均位于预算终点，当前结论限定在 35k 训练预算。延长预算的收益尚未检验。")
add()
add("## 计算成本与归档")
add()
new=cost[(cost.model=="candidate")|((cost.model=="fd")&(cost.seed==888))]
add(f"四次新增训练日志累计用时为 {new.train_hours.sum():.2f} 小时，设备均为 RTX 2080。该字段来自训练循环计时，包含循环中的验证开销，不等同于纯 GPU 内核时间。")
add()
table(["种子","模型","日志用时（小时）","推理（ms/样本）","评估峰值显存（MiB）"],[[int(r.seed),r.model,f"{r.train_hours:.2f}",f"{r.inference_ms:.3f}",f"{r.peak_mb:.2f}"] for r in cost.itertuples()])
add("候选改变初始化，训练后的前向结构和参数量相同；这些延迟观测不支持独立的推理加速结论。")
add()
add("## 阶段判定与后续")
add()
add("三种子平均改善门槛未通过，其余保护条件未触发。按预注册停止本候选的五种子扩展。该结果不支持本次输入投影初始化假设；C2 对 Lie 的初始化敏感性观察仍成立，具体机制尚未解释。")
add()
add("本轮没有新增 S5 结果，无法据此判断是否超过原论文。按路径 A，后续需先完成完整 FD、Lie 效率对照及 siMLPe 参照的兼容性核对，冻结模型清单、检查点和评测协议，再统一进行 S5 测试。该候选的失败结果应纳入最终报告。")
add()
add("## 原始记录索引")
add()
for title,name in [("预注册规则","preregistration.md"),("阶段判定","G2_decision.json"),("三种子及八时点配对差","G2_pairs.csv"),("逐动作逐时点指标","G2_actions.csv"),("权重路径、SHA256 和计算成本","G2_cost.csv"),("队列状态","status.json"),("训练编排代码","run.py")]:
    assert (C/name).exists()
    add(f"- [{title}]({name})")
for tag in ("candidate_304","candidate_2026","fd_888","candidate_888"):
    r=f"{tag}/workspace/runs/full"
    add(f"- {tag}：[训练日志]({r}/train.jsonl) · [配置]({tag}/config.json) · [源码快照]({r}/source/) · [最佳权重记录]({r}/best.json)")
out=C/"FD-siMLPe_C3训练总结报告_20261114.md"
out.write_text(chr(10).join(lines),encoding="utf8")
print(out)
print("new_training_hours",new.train_hours.sum())
print("means",pairs.fd.mean(),pairs.candidate.mean())


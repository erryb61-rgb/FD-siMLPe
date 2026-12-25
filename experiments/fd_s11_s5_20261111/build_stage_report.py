"""Aggregate B through C3, counting each new training once."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
S=Path(__file__).resolve().parent
ROOT=S.parents[1]
B=S.parent/"fd_next_20261109"
C=S/"C3_candidate_multiseed"
def read(p):return json.loads(p.read_text(encoding="utf8"))
L=[]
def add(s=""):L.append(s)
def tab(h,rows):
    add("| "+" | ".join(h)+" |");add("| "+" | ".join(["---"]*len(h))+" |")
    for r in rows:add("| "+" | ".join(map(str,r))+" |")
    add()
runs=[]
for seed in (304,2026):
    for mode in ("full","lie"):runs.append(("B",f"{mode}_{seed}",B/f"trials/B_{mode}_{seed}/workspace/runs/{mode}"))
for tag in ("R1","R4","R2","R3"):runs.append(("C2",tag,S/f"C2_rng_factorial/{tag}/workspace/runs/lie"))
for tag in ("candidate_304","candidate_2026","fd_888","candidate_888"):runs.append(("C3",tag,C/f"{tag}/workspace/runs/full"))
rows=[];horizons=[];trajectories=[];actionrows=[]
for phase,tag,run in runs:
    assert read(run/"status.json")==dict(state="completed",iteration=35000)
    best=read(run/"best.json");v=read(run/f"validation-{best['iteration']}.json")
    log=[json.loads(x) for x in (run/"train.jsonl").read_text().splitlines()]
    rows.append(dict(phase=phase,run=tag,updates=35000,s11=best["validation_mean_mm"],hours=log[-1]["elapsed_seconds"]/3600))
    horizons.append([phase,tag]+[f"{x:.4f}" for x in v["mpjpe_mm"]])
    trajectory=[phase,tag]
    for step in range(5000,35001,5000):
        trajectory.append(f'{np.mean(read(run/f"validation-{step}.json")["mpjpe_mm"]):.4f}')
    trajectories.append(trajectory)
    for action,vals in v["per_action_mm"].items():actionrows.append(dict(phase=phase,run=tag,action=action,mean=np.mean(vals)))
df=pd.DataFrame(rows)
add("# FD-siMLPe 阶段全部训练总结报告")
add()
add("归档日期为 2026 年 11 月 14 日。范围覆盖 B 跨种子验证、C0/C1 协议与行为诊断、C2 随机性控制、C3 初始化候选筛选；B 阶段使用的两个历史种子 888 模型另作参考列出。此前更早的动力学消融属于背景，本报告不将其计入本阶段新增训练。")
add()
add("**本阶段完成 12 次新增训练，共 420,000 次参数更新。Lie 的跨种子精度优势未确认；C2 显示所测试组合中初始化影响较大；C3 的输入投影初始化候选平均改善只有 0.0035 mm，未晋级。完整 FD 继续作为后续最终对照。**")
add()
add("## 统一协议与完成状态")
add()
add("Human3.6M 训练主体 S1/S6/S7/S8/S9，S11 用于验证和选择检查点。25 Hz，历史 50 帧，训练预测 10 帧，评估滚动 10+10+5。每次训练 35,000 步，每 5,000 步验证与存档，微批次 32、累计 8 次。评估使用 legacy32_fill、15 动作各 256 窗口、动作与八时点等权平均 MPJPE，单位 mm。八时点为 80、160、320、400、560、720、880、1000 ms。")
add()
add("四个 B 阶段新增检查点的 480 个动作×时点指标在 C0 中复算，最大绝对差为 0 mm。后续沿用该验证实现与主体划分。所有新增训练正常完成，最佳检查点均在 35,000 步。本阶段未执行新的 S5 正式测试，当前结论均基于 S11。")
add()
add("## 全部新增训练清单")
add()
tab(["阶段","实验","更新步数","最佳 S11（mm）","日志用时（小时）"],[[r.phase,r.run,r.updates,f"{r.s11:.6f}",f"{r.hours:.2f}"] for r in df.itertuples()])
add(f"新增训练日志累计用时 {df.hours.sum():.2f} 小时。B、C2、C3 分别为 "+ "、".join(f"{df[df.phase==p].hours.sum():.2f}" for p in ("B","C2","C3"))+" 小时。日志用时包含循环内验证及可能的暂停，属于墙钟用时，不应等同于纯 GPU 计算小时。重复使用基线不重复计费。")
add()
add("## B 跨种子验证")
add()
b=pd.read_csv(B/"results/metrics_per_seed.csv")
br=[]
for seed in (888,304,2026):
    g=b[b.seed==seed].set_index("variant");f=g.loc["full","s11_mean8_mm"];l=g.loc["lie","s11_mean8_mm"]
    br.append([seed,f"{f:.6f}",f"{l:.6f}",f"{f-l:+.6f}","历史参考" if seed==888 else "本阶段新增"])
tab(["种子","完整 FD","Lie","FD−Lie","来源"],br)
add("三种子平均配对差 +0.053941 mm，样本标准差 2.386029 mm。304 与 888 的 Lie 在八时点均领先，2026 在八时点均落后，结论为 B-ambiguous。历史 888 缺少 B 新训练中的模型构造后增强随机流重置，因此三种子汇总包含这一训练实现差异，严格后续配对应重训该基线。")
add()
add("## C0/C1 诊断")
add()
add("C0 锁定数据划分、窗口清单、评估脚本和权重哈希。C1 在前 5,000 步的 51 个训练日志点中发现，Lie 2026 有 49 个点的位置损失高于 Lie 304。逐动作最佳验证结果中，Lie 304 领先 13/15 动作，Lie 2026 仅领先 walkingdog。")
add()
add("序列级分析使用同一窗口清单，共有 61,440 行双模型配对误差。每动作仅两个原始录制片段，聚类重采样区间仅作描述。日志缺少逐步逐参数梯度，首次验证发生在 5k，具体失稳起点及因果机制仍未定位。")
add()
add("## C2 初始化与数据流交叉控制")
add()
r=pd.read_csv(S/"C2_rng_factorial/results.csv")
tab(["试验","初始化种子","数据及增强种子","最佳 S11"],[[v.trial,v.init,v.data,f"{v.s11_mm:.6f}"] for v in r.itertuples()])
add("R1、R4 在拆分 RNG 配置后的代码上重跑，七个检查点均通过历史指标复现门槛。固定数据流，将初始化 304 换为 2026，误差增加 2.645 / 3.526 mm；固定初始化，改用数据流 2026，增加 0.642 / 1.523 mm。交互差为 0.881 mm，说明两个因素的影响存在依赖。")
add()
add("该矩阵支持在所测试的两个初始化和两个数据流组合中，初始化影响较大。数据因素联合改变 shuffle 与增强，无法单独归因于其中一项。每格只有一次确定性训练，尚不足以推广为所有种子的总体规律或认定唯一原因。")
add()
add("## C3 单因素候选")
add()
add("本轮选择完整 FD 输入投影初始化作为探索因素，将 66×117 权重的非零奇异值均衡化并保留 Frobenius 范数。预检确认仅该张量改变，其他初始权重与 RNG 状态相同，参数量均为 144,991。C2 的证据来自 Lie，将其推广到完整 FD 输入层属于本轮检验假设。")
add()
p=pd.read_csv(C/"G2_pairs.csv")
tab(["种子","配对完整 FD","候选","FD−候选"],[[int(x.seed),f"{x.fd:.6f}",f"{x.candidate:.6f}",f"{x.delta:+.6f}"] for x in p.itertuples()])
add(f"三种子均值分别为 {p.fd.mean():.6f} 与 {p.candidate.mean():.6f} mm；平均改善 {p.delta.mean():.6f} mm，配对差样本标准差 {p.delta.std():.6f} mm。虽有 2/3 种子改善，平均改善未达到预注册 0.5 mm 门槛，故 G2_no_go，未扩展至五种子。888 基线已按 B 规则重训，避免用历史 54.651 mm 进行不一致配对。")
add()
add("## 全部新增训练的八时点结果")
add()
tab(["阶段","实验","80","160","320","400","560","720","880","1000"],horizons)
add("## 每 5,000 步的 S11 轨迹")
add()
tab(["阶段","实验","5k","10k","15k","20k","25k","30k","35k"],trajectories)
add("全部最佳检查点位于预算终点，尚不能宣称充分收敛。当前结论限定为统一 35k 预算；若另开延长预算实验，需预先对参与比较的模型统一规定。")
add()
add("## 全部新增训练的逐动作八时点均值")
add()
aa=pd.DataFrame(actionrows)
for phase in ("B","C2","C3"):
    add(f"### {phase}")
    add()
    pivot=aa[aa.phase==phase].pivot(index="action",columns="run",values="mean")
    tab(["动作"]+list(pivot.columns),[[a]+[f"{v:.4f}" for v in vals] for a,vals in pivot.iterrows()])
add("## 当前研究结论与后续")
add()
add("本阶段建立了可复算的 S11 对照和随机性控制证据，完整 FD 在已测试种子下表现较稳定。Lie 的效率优势可作为单独研究结果，但其精度优势尚未跨种子成立。输入投影初始化候选未达到预注册精度门槛，失败结果应完整保留。")
add()
add("S5 正式测试仍待完成模型兼容性核对、清单和检查点冻结。应按路径 A 统一测试冻结的完整 FD、Lie 效率对照及同协议 siMLPe 参照，报告全部种子和动作。当前没有本阶段 S5 结果可用于声称超过论文。")
add()
add("## 归档索引")
add()
links=[
("最新执行方案","../../FD-siMLPe_S11到S5分阶段验证与改进方案_20261111.md"),
("B 完整训练日志","../fd_next_20261109/FD-siMLPe_B阶段完整训练日志_20261111.md"),
("C0 协议锁定","protocol/C0_protocol_lock.md"),
("C1 早期训练诊断","diagnostics/C1_early_training_audit.md"),
("C1 配对序列结果","diagnostics/C1_sequence_paired_errors.csv"),
("C2 四格结果与权重哈希","C2_rng_factorial/results.csv"),
("C2 因素差值","C2_rng_factorial/contrasts.json"),
("C3 详细报告","C3_candidate_multiseed/FD-siMLPe_C3训练总结报告_20261114.md"),
("C3 权重路径与 SHA256","C3_candidate_multiseed/G2_cost.csv")]
for title,path in links:
    assert (S/path).exists(),path
    add(f"- [{title}]({path})")
for phase,tag,run in runs:
    rel=Path(__import__("os").path.relpath(run,S)).as_posix()
    add(f"- {phase} {tag}：[源码]({rel}/source/) · [配置]({rel}/config.json) · [逐步日志]({rel}/train.jsonl) · [最佳检查点]({rel}/best.json)")
out=S/"FD-siMLPe_B至C3全阶段训练总结报告_20261114.md"
out.write_text(chr(10).join(L),encoding="utf8")
print("runs",len(df),"hours",df.hours.sum(),"size",out.stat().st_size)

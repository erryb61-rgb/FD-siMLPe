"""Report complete frozen S5 matrix and verify predictions reproduce metrics."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def save(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8")
h=pd.read_csv(D/"results/per_seed_per_horizon.csv").set_index("model")
a=pd.read_csv(D/"results/per_seed_per_action.csv")
eff=pd.read_csv(D/"results/efficiency.csv")
freeze=read(D/"protocol/model_freeze_manifest.json")
cfg=read(D/"protocol/evaluator_config.json")
assert len(h)==7 and len(a)==105 and len(eff)==7
target=np.load(D/"predictions/target_xyz_m.npy",mmap_mode="r")
manifest=read(D/"protocol/s5_test_window_manifest.json")
actions=[w["action"] for w in manifest["windows"]]
checks=[]
for name in h.index:
    p=np.load(D/f"predictions/{name}.npz")
    filled=np.array(target)
    filled[:,:,cfg["joint_ids"]]=p["prediction"]
    filled[:,:,cfg["fill_dst"]]=filled[:,:,cfg["fill_src"]]
    err=np.linalg.norm(filled-target,axis=-1).mean(-1)*1000
    np.testing.assert_allclose(err,p["error_mm"],atol=.001,rtol=0)
    vals=np.mean([err[np.array(actions)==act][:,cfg["frames"]].astype(float).mean(0) for act in sorted(set(actions))],0)
    np.testing.assert_allclose(vals,h.loc[name,[str(t) for t in cfg["times_ms"]]].values.astype(float),atol=.001,rtol=0)
    checks.append(dict(model=name,recomputed=True))
reference=float(h.loc["simlpe","mean8_mm"])
paired=[]
for seed in (304,2026,888):
    f=h.loc[f"full_{seed}"];l=h.loc[f"lie_{seed}"]
    paired.append(dict(seed=seed,fd_minus_lie=f.mean8_mm-l.mean8_mm,fd_minus_simlpe=f.mean8_mm-reference,lie_minus_simlpe=l.mean8_mm-reference,**{f"fd_minus_lie_{t}":f[str(t)]-l[str(t)] for t in cfg["times_ms"]}))
pd.DataFrame(paired).to_csv(D/"results/paired_differences.csv",index=False)
summary=[]
for group in ("simlpe","full","lie"):
    values=h[h.index.str.startswith(group)].mean8_mm
    summary.append(dict(model=group,n=len(values),mean_mm=values.mean(),sample_sd_mm=values.std() if len(values)>1 else None,minus_simlpe_mm=values.mean()-reference))
pd.DataFrame(summary).to_csv(D/"results/cross_seed_summary.csv",index=False)
save(D/"results/summary.json",dict(groups=summary,paired=paired,verification=checks,window_sha256=cfg["window_sha256"],evaluator_sha256=cfg["script_sha256"]))
lines=[]
def add(s=""):lines.append(s)
def table(head,rows):
    add("| "+" | ".join(head)+" |");add("| "+" | ".join(["---"]*len(head))+" |")
    for row in rows:add("| "+" | ".join(map(str,row))+" |")
    add()
add("# FD-siMLPe S5 正式测试总结报告")
add()
add("日期为 2026 年 11 月 15 日。版本 formal_eval_v1，全部 7 个冻结模型使用同一 S5 清单，预测已归档并独立复算。S11 负责选模，S5 执行期间未修改模型或筛选种子。")
add()
add("## 每种子八时点 MPJPE")
add()
table(["模型"]+[str(t) for t in cfg["times_ms"]]+["八时点均值（mm）"],[[name]+[f"{r[str(t)]:.4f}" for t in cfg["times_ms"]]+[f"{r.mean8_mm:.4f}"] for name,r in h.iterrows()])
add("## 跨种子统计")
add()
table(["模型","种子数","均值（mm）","样本标准差","减 siMLPe（mm）"],[[s["model"],s["n"],f'{s["mean_mm"]:.4f}',"不适用" if s["sample_sd_mm"] is None else f'{s["sample_sd_mm"]:.4f}',f'{s["minus_simlpe_mm"]:+.4f}'] for s in summary])
add("siMLPe 为已有 35k 单权重，其原始训练种子和完整训练配置未知。已严格载入参数，并与原模型类进行同输入输出验证；它是同一评测协议的外部参照。FD 与 Lie 的三个种子为 304、2026、888。三种子样本有限，本报告使用样本标准差描述离散度，未将重叠窗口视为独立统计样本。")
add()
add("## 配对差")
add()
table(["种子","FD−Lie","FD−siMLPe","Lie−siMLPe"],[[r["seed"]]+[f'{r[k]:+.4f}' for k in ("fd_minus_lie","fd_minus_simlpe","lie_minus_simlpe")] for r in paired])
add("FD−Lie 为正表示 Lie 误差更低；相对 siMLPe 的正差表示该模型误差更高。")
add()
add("## S11 与 S5 并列")
add()
table(["模型","S11 选模指标","S5 正式指标"],[[m["name"],"外部权重，未据此选模" if m["s11_mm"] is None else f'{m["s11_mm"]:.4f}',f'{h.loc[m["name"],"mean8_mm"]:.4f}'] for m in freeze["models"]])
add("## 全部动作结果")
add()
pv=a.pivot(index="action",columns="model",values="mean8_mm")
table(["动作"]+list(pv.columns),[[name]+[f"{x:.3f}" for x in row] for name,row in pv.iterrows()])
add("完整逐动作八时点见 per_seed_per_action.csv，报告未依据误差剔除任何动作或窗口。")
add()
add("## 效率")
add()
table(["模型","参数量","ms/样本均值","ms/样本标准差","峰值 allocated MiB"],[[r.model,r.params,f"{r.ms_per_sample_mean:.4f}",f"{r.ms_per_sample_sd:.4f}",f"{r.peak_mb:.2f}"] for r in eff.itertuples()])
add("同一 RTX 2080、float32、32 个固定 S11 输入，预热 10 次、正式计时 30 次。计时覆盖 CUDA 同步后的完整 10+10+5 滚动，不含数据读取、CPU/GPU 传输及指标计算。每次批量耗时除以 32 为每样本耗时；显存为 PyTorch allocated 峰值，包含模型和相关常驻张量。详细环境见 logs/environment.json。")
add()
add("## 结果解释")
add()
fd=summary[1];lie=summary[2]
add(f'完整 FD 的 S5 均值为 {fd["mean_mm"]:.4f} mm，相对 siMLPe 的差值为 {fd["minus_simlpe_mm"]:+.4f} mm。直接 Lie 的均值为 {lie["mean_mm"]:.4f} mm，相对 siMLPe 的差值为 {lie["minus_simlpe_mm"]:+.4f} mm。')
add("当前完整 FD 未达到同协议 siMLPe 的精度。" if fd["minus_simlpe_mm"]>0 else "完整 FD 在本次同协议评测的平均误差低于 siMLPe，需结合全部种子和动作判断适用范围。")
add("后续研究需要另行登记假设、预算和开发协议。本次 S5 结果封存，后续调整不能再把同一 S5 声称为未使用的最终测试。论文原表的数值未直接替代本次同协议参照。")
add()
add("## 冻结与归档")
add()
add(f'窗口 SHA256 为 {cfg["window_sha256"]}。评测脚本 SHA256 为 {cfg["script_sha256"]}。清单包含 3,840 个抽样项，15 动作每动作 256，重复起点按原项目规则保留。')
add()
for title,path in [("模型冻结清单","protocol/model_freeze_manifest.json"),("S5 窗口清单","protocol/s5_test_window_manifest.json"),("协议审计","protocol/protocol_audit.md"),("固定输入检查","logs/compatibility_check.json"),("补训复算","logs/lie888_s11_recomputed.json"),("逐种子八时点","results/per_seed_per_horizon.csv"),("逐动作","results/per_seed_per_action.csv"),("配对差","results/paired_differences.csv"),("跨种子汇总","results/cross_seed_summary.csv"),("效率","results/efficiency.csv"),("补训 RNG 初态","Lie_888/workspace/runs/lie/initial_rng_states.pth"),("补训日志","Lie_888/workspace/runs/lie/train.jsonl")]:
    assert (D/path).exists();add(f"- [{title}](../{path})")
for name in h.index:add(f"- [{name} 原始预测](../predictions/{name}.npz)")
(D/"report/FD-siMLPe_S5正式测试总结报告.md").write_text(chr(10).join(lines),encoding="utf8")
save(D/"results/deliverable_hashes.json",{str(p.relative_to(D)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ("results","report","predictions","logs") for p in (D/folder).rglob("*") if p.is_file() and p.name!="deliverable_hashes.json"})
save(D/"status.json",dict(stage="completed",models=7,formal_test_complete=True,predictions_recomputed=True,report="report/FD-siMLPe_S5正式测试总结报告.md"))
print(summary)

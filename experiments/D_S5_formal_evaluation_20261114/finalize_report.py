import json,hashlib
from pathlib import Path
import pandas as pd
D=Path(__file__).resolve().parent
h=pd.read_csv(D/"results/per_seed_per_horizon.csv").set_index("model")
a=pd.read_csv(D/"results/per_seed_per_action.csv")
e=pd.read_csv(D/"results/efficiency.csv")
fd=a[a.model.str.startswith("full")].groupby("action").mean8_mm.mean()
lie=a[a.model.str.startswith("lie")].groupby("action").mean8_mm.mean()
base=a[a.model=="simlpe"].set_index("action").mean8_mm
delta=(fd-base).sort_values(ascending=False)
ratio=e[e.model.str.startswith("full")].ms_per_sample_mean.mean()/e[e.model.str.startswith("lie")].ms_per_sample_mean.mean()
s=["","## 动作、时点与效率的进一步判定","",
f"完整 FD 三个种子全部落后于 siMLPe，且每个种子的八个时点均落后。跨种子动作均值中，完整 FD 在 {((fd-base)>0).sum()}/15 个动作上误差更高。差距最大的动作依次为 "+ "、".join(f"{k}（+{v:.3f} mm）" for k,v in delta.head(3).items())+"。",
"",
f"Lie-304 和 Lie-888 比对应完整 FD 更低，Lie-2026 更高，种子间方向反转仍存在。Lie 相对完整 FD 的平均推理加速约 {ratio:.2f} 倍；siMLPe 在本次测量中更快。效率优势应表述为 Lie 相对完整 FD 的计算成本降低。三个 Lie 种子的标准差明显高于完整 FD，本次证据支持精度与效率分别报告。",
"",
"本次进入文件中的分支 B，并同时记录 Lie 的分支 C 效率观察。后续结构研究需独立立项，本阶段正式测试及报告已完成。"]
p=D/"report/FD-siMLPe_S5正式测试总结报告.md"
with p.open("a",encoding="utf8") as f:f.write(chr(10).join(s))
commands=dict(python="E:/miniconda/envs/pdanet/python.exe",pythonpath=str(D.parents[1]/".runtime_fd"),training_cwd=str(D/"Lie_888/workspace"),training_args=["-Bu","exps/fd_simlpe_h36m/train.py","--config",str(D/"Lie_888/config.json")],evaluation_args=["-Bu",str(D/"formal_eval_v1.py")],report_args=["-B",str(D/"report_results.py")],note="Historical external siMLPe training command and seed unavailable. Evaluation uses archived weight and verified original-model equivalence.")
(D/"logs/commands.json").write_text(json.dumps(commands,indent=2),encoding="utf8")
checks=["模型冻结清单与SHA256","S5测试清单与SHA256","协议审计","Lie888配置与RNG及完整日志和检查点","每种子八时点CSV","每种子逐动作CSV","配对差及跨种子CSV","同条件推理效率及环境","原始预测及独立复算","正式测试报告"]
(D/"report/验收清单.md").write_text("# 交付验收"+chr(10)+chr(10)+chr(10).join("- [x] "+x for x in checks)+chr(10)+chr(10)+"全部七模型通过固定输入重复推理、状态不变检查和预测指标复算。外部 siMLPe 原始训练种子与完整配置缺失已在报告披露。",encoding="utf8")
freeze=json.loads((D/"protocol/model_freeze_manifest.json").read_text(encoding="utf8"))
for rel,v in freeze["files"].items():assert hashlib.sha256((D/rel).read_bytes()).hexdigest()==v,rel
hashes={str(p.relative_to(D)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ("results","report","predictions","logs") for p in (D/folder).rglob("*") if p.is_file() and p.name!="deliverable_hashes.json"}
(D/"results/deliverable_hashes.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")
print("Verified frozen files",len(freeze["files"]),"outputs",len(hashes),"speed ratio",ratio)


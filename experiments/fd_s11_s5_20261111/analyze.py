"""Summarize S11 evidence on locked windows. Never instantiate the test split."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from recompute import S,B,D,P,TIMES,read,ws
from lib.geometry.skeleton import h36m_skeleton

def early():
    rows=[]; heads=[]
    for seed in (304,2026):
        for mode in ("full","lie"):
            run=B/f"trials/B_{mode}_{seed}/workspace/runs/{mode}"
            for name,out in (("train",rows),("gradient_dynamics_stats",heads)):
                import json
                for line in (run/f"{name}.jsonl").read_text().splitlines():
                    r=json.loads(line)
                    losses=r.pop("losses")
                    out.append(dict(model=mode,seed=seed,**r,**losses))
    allrows=pd.DataFrame(rows)
    df=allrows[allrows.iteration<=5000]
    df.to_csv(D/"C1_early_raw.csv",index=False)
    pd.DataFrame(heads).query("iteration<=5000").to_csv(D/"C1_head_raw.csv",index=False)
    metrics=["total","xyz","velocity","control","control_smooth","gradient_norm","lr"]
    assert np.isfinite(df[metrics].values).all()
    summary=df.groupby(["model","seed"])[metrics].agg(["mean","median","max"])
    summary.to_csv(D/"C1_gradient_summary.csv")
    for limit in (5000,35000):
        fig,axs=plt.subplots(2,1,sharex=True,figsize=(10,7))
        for tag,g in allrows[allrows.iteration<=limit].groupby(["model","seed"]):
            for ax,col in zip(axs,["total","gradient_norm"]):
                ax.plot(g.iteration,g[col],label=str(tag),linewidth=.8)
                ax.set_ylabel(col)
        axs[0].legend();axs[1].set_xlabel("Optimizer update")
        fig.tight_layout();fig.savefig(D/f"C1_training_{limit}.png");plt.close(fig)
    lie=df[df.model=="lie"].pivot(index="iteration",columns="seed",values="xyz")
    (D/"C1_early_training_audit.md").write_text(f"""# 前 5,000 步训练复核

四组各有 {len(lie)} 个已记录更新点。Lie 2026 的 xyz 损失在 {int((lie[2026]>lie[304]).sum())} 个点高于 Lie 304。各分项及全模型梯度的均值、中位数、最大值见 C1_gradient_summary.csv。所有记录点数值有限。源代码在每一步检查非有限损失与梯度，clip_grad_norm_ 上限为无穷大，未启用有限阈值裁剪。

两张图均使用原始记录，无平滑，同一面板的曲线共用坐标轴。头部统计每 500 步及首步采样，Lie 提供输出层梯度范数，逐参数、逐步梯度缺失。不同数据顺序意味着逐步损失并非来自相同样本。首次 S11 验证在第 5,000 步，现有证据无法确定反转的起始步。
""",encoding="utf8")

def sequences():
    assert len(read(P/"C0_verified.json"))==4
    windows=pd.read_csv(P/"s11_windows_manifest.csv")
    frames=[];gallery=D/"C1_failure_gallery";gallery.mkdir(exist_ok=True)
    truth=np.load(D/"s11_target.npy",mmap_mode="r")
    edges=h36m_skeleton().edges
    for seed in (304,2026):
        packs=[np.load(D/f"{mode}_{seed}.npz") for mode in ("full","lie")]
        f,l=[p["errors"] for p in packs]
        df=windows.loc[windows.index.repeat(8)].reset_index(drop=True)
        df["seed"]=seed;df["timepoint_ms"]=np.tile(TIMES,len(windows))
        df["full_mpjpe_mm"]=f.flatten();df["lie_mpjpe_mm"]=l.flatten()
        df["delta_mm"]=df.full_mpjpe_mm-df.lie_mpjpe_mm
        frames.append(df)
        poses=[p["poses"] for p in packs]
        for act in ("walking","walkingtogether","takingphoto","walkingdog"):
            ix=np.flatnonzero(windows.action==act)
            idx=ix[np.abs((f-l)[ix].mean(1)).argmax()]
            fig,axes=plt.subplots(1,3,figsize=(10,4),sharex=True,sharey=True)
            for ax,arr,title in zip(axes,[truth,*poses],["S11 target","FD","Lie"]):
                for a,b in edges:
                    pts=arr[idx,-1,[a,b],:]
                    ax.plot(pts[:,0],pts[:,1],color="tab:blue")
                ax.set_aspect("equal");ax.set_title(title)
            fig.suptitle(f"{windows.iloc[idx].sample_id} | seed {seed} | 1000 ms (x,y)")
            fig.tight_layout();fig.savefig(gallery/f"{seed}_{act}.png");plt.close(fig)
        for pack in packs:pack.close()
    df=pd.concat(frames)
    df.to_csv(D/"C1_sequence_paired_errors.csv",index=False)
    df.groupby(["seed","action","timepoint_ms"]).delta_mm.mean().to_csv(D/"C1_action_horizons.csv")
    rows=[]
    for (seed,act),g in df.groupby(["seed","action"]):
        w=g.groupby(["sequence_id","sample_id"]).delta_mm.mean().reset_index()
        seq=w.groupby("sequence_id").delta_mm.mean().values
        assert len(seq)==2 and len(w)==256
        # Exact distribution over all four equal-size two-cluster bootstrap draws.
        draws=np.add.outer(seq,seq).flatten()/2
        rows.append(dict(seed=seed,action=act,mean=w.delta_mm.mean(),median=w.delta_mm.median(),p10=w.delta_mm.quantile(.1),p90=w.delta_mm.quantile(.9),lie_worse_over_1_5mm=(w.delta_mm< -1.5).mean(),clusters=2,cluster_boot_low=np.quantile(draws,.025),cluster_boot_high=np.quantile(draws,.975)))
    tab=pd.DataFrame(rows)
    tab.to_csv(D/"C1_per_action_summary.csv",index=False)
    wins=tab.groupby("seed")["mean"].apply(lambda v:int((v>0).sum()))
    (D/"C1_findings.md").write_text(f"""# S11 配对误差与 C2 假设

同一份清单含 3,840 个窗口抽样项，重复起点保留出现序号。两种子 × 八时点共 {len(df):,} 行，每行同时保存 FD 与 Lie。按窗口八时点均值判定 Lie 比 FD 高出 1.5 mm 的描述性失败比例。每个动作只有两个录制片段，区间按片段而非窗口重采样，仅作描述。

Lie 的动作均值领先数分别为 304 的 {wins[304]}/15 和 2026 的 {wins[2026]}/15。图集为四个重点动作中配对差绝对值最大的窗口，未查阅 S5。训练起始随机性尚未定位。可反驳假设为固定初始化后，改用 2026 的数据顺序与增强流仍会使 S11 变差。若两个初始化下的差值方向相反，则简单的数据顺序主效应解释不成立。C2 使用同一 Lie 结构，交叉初始化和数据流，并复跑两个对角线。
""",encoding="utf8")
if __name__=="__main__":
    import sys
    if sys.argv[1]=="early": early()
    else: sequences()

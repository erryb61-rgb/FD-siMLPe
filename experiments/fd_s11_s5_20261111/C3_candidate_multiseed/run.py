"""C3 matched full-FD input projection initialization experiment, S11 only."""
import csv
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

C=Path(__file__).resolve().parent
S=C.parent
B=S.parent/"fd_next_20261109"
BASE=B/"trials/B_full_304"
def read(p): return json.loads(p.read_text(encoding="utf8"))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(p)
def table(name,rows):
    with (C/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def status(state,active=None,**kw):
    save(C/"status.json",dict(state=state,active=active,pid=os.getpid(),updated=datetime.datetime.now().astimezone().isoformat(),**kw))
def prep(seed,candidate):
    tag=("candidate" if candidate else "fd")+f"_{seed}"
    trial=C/tag
    trial.mkdir(exist_ok=False)
    ws=trial/"workspace"
    for folder in ("exps","lib","tests"):
        for src in (BASE/"workspace"/folder).rglob("*.py"):
            dst=ws/src.relative_to(BASE/"workspace")
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
    cfg=read(BASE/"config.json")
    cfg.update(seed=seed,orthogonal_input_init=candidate)
    save(trial/"config.json",cfg)
    model=ws/"lib/models/fd_simlpe.py"
    src=model.read_text()
    anchor="        if self.mode in ('free_control', 'damping', 'potential', 'full'):"
    assert src.count(anchor)==1
    code="""        if config.get('orthogonal_input_init', False):
            with torch.no_grad():
                weight = self.backbone.motion_fc_in.weight
                u, singular, vh = torch.linalg.svd(weight.double(), full_matrices=False)
                scale = singular.norm() / math.sqrt(len(singular))
                weight.copy_(scale * (u @ vh))
"""
    model.write_text(src.replace(anchor,code+anchor))
    save(trial/"manifest.json",{str(p.relative_to(trial)):sha(p) for p in trial.rglob("*") if p.is_file()})
    return trial
def check(t):
    import torch
    ws=t/"workspace"
    sys.path[:0]=[str(ws),str(ws/"lib"),str(ws/"exps/fd_simlpe_h36m")]
    from common import seed_all
    from lib.models.fd_simlpe import FDSiMLPe
    cfg=read(t/"config.json")
    nets=[];rng=[]
    for flag in (False,True):
        seed_all(cfg["seed"])
        nets.append(FDSiMLPe(dict(cfg,orthogonal_input_init=flag)))
        rng.append(torch.get_rng_state())
    assert torch.equal(*rng)
    a,b=[m.state_dict() for m in nets]
    key="backbone.motion_fc_in.weight"
    assert [k for k in a if not torch.equal(a[k],b[k])]==[key]
    sv=torch.linalg.svdvals(b[key].double())
    assert sv.max()/sv.min()<1.00001 and abs(a[key].norm().item()-b[key].norm().item())<1e-5
    save(t/"preflight.json",dict(only_changed=key,identical_rng=True,condition_number=float(sv.max()/sv.min()),parameter_count=sum(p.numel() for p in nets[1].parameters())))
def train(seed,candidate):
    t=prep(seed,candidate);ws=t/"workspace"
    status("preflight",t.name)
    subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"check",str(t)],check=True)
    status("training",t.name)
    with (t/"stdout.log").open("x") as out,(t/"stderr.log").open("x") as err:
        subprocess.run([sys.executable,"-Bu","exps/fd_simlpe_h36m/train.py","--config",str(t/"config.json")],cwd=ws,stdout=out,stderr=err,check=True)
    run=ws/"runs/full"
    assert read(run/"status.json")==dict(state="completed",iteration=35000)
def assess(seeds,stage):
    detailed=[]; pairs=[]; costs=[]
    for seed in seeds:
        vals=[]
        for name in ("fd","candidate"):
            t=B/f"trials/B_full_{seed}" if name=="fd" and seed in (304,2026) else C/f"{name}_{seed}"
            run=t/"workspace/runs/full"
            best=read(run/"best.json")
            v=read(run/f"validation-{best['iteration']}.json")
            vals.append(np.array(v["mpjpe_mm"]))
            for action,data in v["per_action_mm"].items():
                for ms,mm in zip(v["time_ms"],data): detailed.append(dict(seed=seed,model=name,action=action,time_ms=ms,mpjpe_mm=mm))
            log=json.loads((run/"train.jsonl").read_text().splitlines()[-1])
            costs.append(dict(seed=seed,model=name,step=best["iteration"],checkpoint=str(run/best["checkpoint"]),sha256=sha(run/best["checkpoint"]),params=v["parameters"],train_hours=log["elapsed_seconds"]/3600,inference_ms=v["milliseconds_per_sample"],peak_mb=v["peak_allocated_mb"],gpu=read(run/"environment.json")["gpu"]))
        delta=vals[0]-vals[1]
        pairs.append(dict(seed=seed,fd=vals[0].mean(),candidate=vals[1].mean(),delta=delta.mean(),**dict(zip(map(str,v["time_ms"]),delta))))
    for name,rows in [("actions",detailed),("pairs",pairs),("cost",costs)]:table(f"{stage}_{name}.csv",rows)
    ds=np.array([p["delta"] for p in pairs])
    passes=bool(ds.mean()>=.5 and (ds>0).sum()>=(2 if stage=="G2" else 4) and ds.min()>=-1.5 and all(np.mean([p[k] for p in pairs])>=-.5 for k in ("80","720","880","1000")))
    save(C/f"{stage}_decision.json",dict(passed=passes,mean_mm=ds.mean(),sample_sd_mm=ds.std(ddof=1),winners=int((ds>0).sum()),minimum_mm=ds.min()))
    return passes
def main():
    assert read(S/"C2_rng_factorial/status.json")["state"]=="completed"
    if (C/"status.json").exists():raise FileExistsError("queue already launched")
    save(C/"queue_manifest.json",dict(preregistration=sha(C/"preregistration.md"),runner=sha(Path(__file__)),start=datetime.datetime.now().astimezone().isoformat()))
    try:
        for seed,variant in [(304,True),(2026,True),(888,False),(888,True)]:train(seed,variant)
        if not assess([304,2026,888],"G2"):
            status("completed",decision="G2_no_go");return
        for seed in (1777,4096):
            for variant in (False,True):train(seed,variant)
        ok=assess([304,2026,888,1777,4096],"G3")
        status("completed",decision="G3_review_for_freeze" if ok else "G3_no_go")
    except BaseException as e:
        before=read(C/"status.json") if (C/"status.json").exists() else {}
        status("failed",before.get("active"),error=repr(e));raise
if __name__=="__main__":
    if len(sys.argv)>1:check(Path(sys.argv[2]))
    else:main()

"""Run the preregistered Lie RNG factorial in isolated source snapshots."""
import csv
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

S=Path(__file__).resolve().parent
B=S.parent/"fd_next_20261109"
C=S/"C2_rng_factorial"
order=[("R1",304,304),("R4",2026,2026),("R2",304,2026),("R3",2026,304)]
def read(p):return json.loads(p.read_text(encoding="utf8"))
def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8")
    tmp.replace(path)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def status(state,**fields):
    save(C/"status.json",dict(state=state,updated=datetime.datetime.now().astimezone().isoformat(),**fields))
def prepare(tag,i,d):
    trial=C/tag
    base=B/f"trials/B_lie_{i}"
    ws=trial/"workspace"
    for folder in ("lib","exps","tests"):
        for p in (base/"workspace"/folder).rglob("*.py"):
            dst=ws/p.relative_to(base/"workspace")
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dst)
    trainer=ws/"exps/fd_simlpe_h36m/train.py"
    src=trainer.read_text()
    for old,new in [
        ("seed_all(config['seed'])","seed_all(config['seed_init'])"),
        ("config['batch_size'], config['seed'])","config['batch_size'], config['seed_dataloader'])"),
        ("torch.manual_seed(config['seed'])","torch.manual_seed(config['seed_augmentation'])"),
        ("config['seed']+1","config['seed_dataloader']+1")]:
        assert src.count(old)==1,old
        src=src.replace(old,new)
    trainer.write_text(src)
    cfg=read(base/"config.json")
    cfg.update(seed_init=i,seed_dataloader=d,seed_augmentation=d)
    save(trial/"config.json",cfg)
    save(trial/"source_manifest.json",{str(p.relative_to(trial)):sha(p) for p in trial.rglob("*") if p.is_file()})
def main():
    assert len(read(S/"protocol/C0_verified.json"))==4 and (S/"diagnostics/C1_findings.md").exists()
    C.mkdir(exist_ok=False)
    try:
        for tag,i,d in order:prepare(tag,i,d)
        rows=[]
        for tag,i,d in order:
            trial=C/tag; ws=trial/"workspace"
            status("training",active=tag,completed=[r["trial"] for r in rows])
            with (trial/"stdout.log").open("x") as o,(trial/"stderr.log").open("x") as e:
                subprocess.run([sys.executable,"-Bu","exps/fd_simlpe_h36m/train.py","--config",str(trial/"config.json")],cwd=ws,stdout=o,stderr=e,check=True)
            run=ws/"runs/lie"
            best=read(run/"best.json")
            assert read(run/"status.json")==dict(state="completed",iteration=35000)
            if i==d:
                # Reproduction gate at all checkpoints, not only the selected best.
                hist=B/f"trials/B_lie_{i}/workspace/runs/lie"
                for step in range(5000,35001,5000):
                    name=f"validation-{step}.json"
                    assert max(abs(a-b) for a,b in zip(read(run/name)["mpjpe_mm"],read(hist/name)["mpjpe_mm"]))<=0.001,(tag,step)
            rows.append(dict(trial=tag,init=i,data=d,step=best["iteration"],s11_mm=best["validation_mean_mm"],checkpoint_sha256=sha(run/best["checkpoint"])))
            with (C/"results.csv").open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        scores={(r["init"],r["data"]):r["s11_mm"] for r in rows}
        effects=[scores[i,2026]-scores[i,304] for i in (304,2026)]
        save(C/"contrasts.json",dict(data_effect_with_init_304=effects[0],data_effect_with_init_2026=effects[1],interaction=effects[1]-effects[0],init_effect_with_data_304=scores[2026,304]-scores[304,304],init_effect_with_data_2026=scores[2026,2026]-scores[304,2026]))
        status("completed",active=None,completed=[r["trial"] for r in rows])
    except BaseException as error:
        status("failed",error=repr(error));raise
if __name__=="__main__":main()

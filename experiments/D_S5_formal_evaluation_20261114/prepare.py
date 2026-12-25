"""Prepare isolated Lie-888 fairness retraining and read-only source archives."""
import hashlib
import json
import shutil
from pathlib import Path

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
S=ROOT/"experiments/fd_s11_s5_20261111"
B=ROOT/"experiments/fd_next_20261109"
def read(p):return json.loads(p.read_text(encoding="utf8"))
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding="utf8")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name in ("protocol","models","logs","results","predictions","report"): (D/name).mkdir(exist_ok=True)
base=S/"C2_rng_factorial/R1"
trial=D/"Lie_888";ws=trial/"workspace"
for folder in ("exps","lib","tests"):
    for p in (base/"workspace"/folder).rglob("*.py"):
        dest=ws/p.relative_to(base/"workspace")
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
cfg=read(base/"config.json")
cfg.update(seed=888,seed_init=888,seed_dataloader=888,seed_augmentation=888)
save(trial/"config.json",cfg)
trainer=ws/"exps/fd_simlpe_h36m/train.py"
src=trainer.read_text()
anchor="    model = FDSiMLPe(config).to(device)"
src=src.replace(anchor,"    initialization_rng = rng_state()"+chr(10)+anchor)
anchor="    if resume:"+chr(10)+"        checkpoint ="
assert src.count(anchor)==1
src=src.replace(anchor,"""    if resume is None:
        torch.save(dict(initialization=initialization_rng,
                        augmentation=rng_state(),
                        shuffle=sampler.state_dict(),
                        dataloader_seed=config['seed_dataloader']+1),
                   output/'initial_rng_states.pth')
"""+anchor)
trainer.write_text(src)
save(trial/"source_manifest.json",{str(p.relative_to(trial)):sha(p) for p in trial.rglob("*") if p.is_file()})
sources={
"full_304":B/"trials/B_full_304",
"full_2026":B/"trials/B_full_2026",
"full_888":S/"C3_candidate_multiseed/fd_888",
"lie_304":S/"C2_rng_factorial/R1",
"lie_2026":S/"C2_rng_factorial/R4",
}
manifest=[]
for name,t in sources.items():
    mode="full" if name.startswith("full") else "lie"
    run=t/f"workspace/runs/{mode}"
    best=read(run/"best.json")
    cfg=read(run/"config.json")
    assert cfg["mode"]==mode and cfg["iterations"]==35000
    assert not cfg.get("orthogonal_input_init",False)
    assert all(cfg.get(k,cfg["seed"])==cfg["seed"] for k in ("seed_init","seed_dataloader","seed_augmentation"))
    dst=D/"models"/name;dst.mkdir(exist_ok=False)
    shutil.copytree(t/"workspace/lib",dst/"workspace/lib",ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(t/"workspace/exps",dst/"workspace/exps",ignore=shutil.ignore_patterns("__pycache__"))
    for p in (run/best["checkpoint"],run/"config.json",run/"environment.json",run/"best.json",run/f"validation-{best['iteration']}.json"):
        shutil.copy2(p,dst/p.name)
    hashes={str(p.relative_to(dst)):sha(p) for p in dst.rglob("*") if p.is_file()}
    save(dst/"archive_sha256.json",hashes)
    manifest.append(dict(model=name,seed=cfg["seed"],original_run=str(run),checkpoint=best["checkpoint"],sha256=sha(dst/best["checkpoint"]),s11=best["validation_mean_mm"]))
legacy=D/"models/simlpe";legacy.mkdir(exist_ok=False)
shutil.copy2(ROOT/"checkpoints/h36m_model_35000.pth",legacy/"h36m_model_35000.pth")
save(D/"protocol/existing_models_manifest.json",dict(models=manifest,simlpe_weight_sha256=sha(legacy/"h36m_model_35000.pth"),simlpe_seed="unknown; external reference",lie_888="pending retraining",final_freeze_complete=False))
save(D/"status.json",dict(stage="P1_Lie888_training",S5_started=False,remaining=["Lie888 completion and acceptance","siMLPe compatibility audit","S5 window manifest","all-model fixed-input checks","final freeze","formal test and report"]))
print("Prepared Lie888 and archived five trained models plus external weight")


"""Sequential optimization screening with archived sources and resumable checkpoints."""
import csv,datetime,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
S=Path(__file__).resolve().parent;ROOT=S.parents[1]
OPTIONS=[
("O1",{"lambda_velocity":.5}),("O2",{"lambda_velocity":2.}),
("O3",{"lambda_control":0.}),("O4",{"lambda_control":1e-7}),
("O5",{"lambda_control_smooth":0.}),("O6",{"lambda_control_smooth":1e-7}),
("O7",{"learning_rate":1.5e-4,"learning_rate_after":5e-6}),
("O8",{"learning_rate":6e-4,"learning_rate_after":2e-5})]
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf8");tmp.replace(p)
def status(stage,**kw):
    save(S/"status.json",dict(stage=stage,pid=os.getpid(),time=datetime.datetime.now().astimezone().isoformat(),**kw))
def mean(run,step):
    return sum(read(run/f"validation-{step}.json")["mpjpe_mm"])/8
def prepare(tag,mode,seed,steps,changes):
    t=S/"trials"/tag
    if t.exists():return t
    ws=t/"workspace"
    for folder in ("lib","exps","tests"):
        shutil.copytree(S/"template"/folder,ws/folder,ignore=shutil.ignore_patterns("__pycache__"))
    cfg=read(S/"base_config.json")
    cfg.update(mode=mode,seed=seed,seed_init=seed,seed_dataloader=seed,seed_augmentation=seed,iterations=steps)
    cfg.update(changes)
    save(t/"config.json",cfg)
    save(t/"source_manifest.json",{str(p.relative_to(t)):sha(p) for p in t.rglob("*") if p.is_file()})
    return t
def execute(tag,mode,seed,steps,changes):
    t=prepare(tag,mode,seed,steps,changes);ws=t/"workspace";r=ws/"runs/train"
    for rel,h in read(t/"source_manifest.json").items():assert sha(t/rel)==h,rel
    cp=list(r.glob("model-iter-*.pth")) if r.exists() else []
    latest=max(cp,key=lambda p:int(p.stem.split("-")[-1])) if cp else None
    if latest and int(latest.stem.split("-")[-1])>=steps:
        assert (r/f"validation-{steps}.json").exists()
        return r
    attempt=len(list(t.glob("stdout_*.log")))+1
    if latest and (r/"train.jsonl").exists():
        # Keep unsaved-tail evidence and exclude duplicate steps from active logs.
        checkpoint_step=int(latest.stem.split("-")[-1])
        for name in ("train.jsonl","gradient_dynamics_stats.jsonl","parameter_updates.jsonl"):
            p=r/name
            if p.exists():
                shutil.copy2(p,t/f"attempt_{attempt}_before_resume_{name}")
                valid=[x for x in p.read_text().splitlines() if json.loads(x)["iteration"]<=checkpoint_step]
                p.write_text(chr(10).join(valid)+chr(10))
    cmd=[sys.executable,"-Bu","exps/fd_simlpe_h36m/train.py","--config",str(t/"config.json"),"--iterations",str(steps)]
    if latest:cmd+=["--resume",str(latest)]
    save(t/f"command_{attempt}.json",dict(argv=cmd,cwd=str(ws),parent_checkpoint=str(latest) if latest else None,target_updates=steps))
    with (t/f"stdout_{attempt}.log").open("x") as o,(t/f"stderr_{attempt}.log").open("x") as e:
        p=subprocess.Popen(cmd,cwd=ws,stdout=o,stderr=e)
        while p.poll() is None:
            beat=read(r/"heartbeat.json") if (r/"heartbeat.json").exists() else {}
            status("training",active=tag,child_pid=p.pid,iteration=beat.get("iteration",0),target=steps,last_checkpoint=beat.get("last_checkpoint",0),last_training_heartbeat=beat.get("time"),error=None)
            time.sleep(30)
        if p.returncode:raise RuntimeError(f"{tag} failed, exit={p.returncode}; preserved {t}")
    assert read(r/"status.json")==dict(state="completed",iteration=steps)
    return r
def best(run):return read(run/"best.json")["validation_mean_mm"]
def main():
    assert "OK" in (S/"regression.err").read_text()
    assert read(S/"diagnostics/decision.json")["status"]=="passed"
    save(S/"runner_manifest.json",dict(runner=sha(Path(__file__)),requirements=sha(S/"requirements.md")))
    for seed in (304,2026):execute(f"simlpe_{seed}","baseline",seed,35000,{})
    base=ROOT/"experiments/fd_next_20261109/trials/B_full_304/workspace/runs/full"
    rows=[]
    for name,changes in OPTIONS:
        run=execute(f"{name}_304","full",304,15000,changes)
        score=mean(run,15000);gain=mean(base,15000)-score
        rows.append(dict(experiment=name,s11_15k=score,baseline_15k=mean(base,15000),gain=gain,eligible=gain>=.3))
        save(S/"screening.json",rows)
    selected=sorted([r for r in rows if r["eligible"]],key=lambda r:(r["s11_15k"],r["experiment"]))[:2]
    decisions=[]
    for row in selected:
        name=row["experiment"];changes=dict(OPTIONS)[name]
        scores=[]
        for seed in (304,2026):
            run=execute(f"{name}_{seed}","full",seed,35000,changes)
            original=ROOT/f"experiments/fd_next_20261109/trials/B_full_{seed}/workspace/runs/full"
            scores.append(dict(seed=seed,candidate=best(run),full=best(original),simlpe=best(S/f"trials/simlpe_{seed}/workspace/runs/train")))
        gains=[x["full"]-x["candidate"] for x in scores]
        passed=sum(gains)/2>=.5 and min(gains)>=-.5 and sum(x["simlpe"]-x["candidate"] for x in scores)>0
        decisions.append(dict(experiment=name,scores=scores,passed=passed))
    save(S/"two_seed_decisions.json",decisions)
    # Mechanism review is performed using the complete diagnostic evidence,
    # before registering another conditional family or promoting a candidate.
    status("optimization_screening_complete_review_required",screening=rows,decisions=decisions,final_stage_report_complete=False)
except_placeholder=0
if __name__=="__main__":
    try:main()
    except BaseException as error:
        status("failed",error=repr(error));raise

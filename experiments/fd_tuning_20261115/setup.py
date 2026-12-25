"""Create isolated trainer with reproducible instrumentation and 100-step heartbeat."""
import json,hashlib,shutil,difflib
from pathlib import Path
S=Path(__file__).resolve().parent
ROOT=S.parents[1]
base=ROOT/"experiments/fd_s11_s5_20261111/C2_rng_factorial/R1/workspace"
ws=S/"template"
for folder in ("lib","exps","tests"):
    for p in (base/folder).rglob("*.py"):
        q=ws/p.relative_to(base);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
p=ws/"exps/fd_simlpe_h36m/train.py"
original=p.read_text()
code=original.replace("import time","""import time
import os
import datetime""")
code=code.replace("    model = FDSiMLPe(config).to(device)","""    initial_rng = rng_state()
    model = FDSiMLPe(config).to(device)""")
anchor="""    if resume:
        checkpoint ="""
assert code.count(anchor)==1
code=code.replace(anchor,"""    if resume is None:
        torch.save(dict(initialization=initial_rng, augmentation=rng_state(),
                        sampler=sampler.state_dict(),loader_seed=config['seed_dataloader']+1),
                   output/'initial_rng_states.pth')
"""+anchor)
code=code.replace("            optimizer.step()","""            if iteration == 1 or iteration % 500 == 0:
                from tuning_stats import snapshot
                before_update = snapshot(model)
            optimizer.step()
            if iteration == 1 or iteration % 500 == 0:
                from tuning_stats import updates
                updates(output, model, before_update, iteration)
""")
anchor="                print(json.dumps(row, allow_nan=False), flush=True)"
code=code.replace(anchor,anchor+"""
                write_json(output/'heartbeat.json', dict(state='training',pid=os.getpid(),
                           iteration=iteration,last_checkpoint=(iteration//config['save_every'])*config['save_every'],
                           time=datetime.datetime.now().astimezone().isoformat(),error=None))
""")
p.write_text(code)
(S/"trainer_changes.diff").write_text("".join(difflib.unified_diff(original.splitlines(True),code.splitlines(True),fromfile="C2/train.py",tofile="tuning/train.py")))
cfg=json.loads((base.parent/"config.json").read_text())
cfg.update(mode="baseline",seed=304,seed_init=304,seed_dataloader=304,seed_augmentation=304,output_dir="runs/train")
(S/"base_config.json").write_text(json.dumps(cfg,indent=2))
print("Prepared trainer")


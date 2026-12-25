"""Prepare three fresh workspaces and audit matched settings before launch."""
import difflib
import hashlib
import json
import shutil
from pathlib import Path

suite = Path(__file__).resolve().parent
root = suite.parents[1]
reference = root/'experiments/fd_chain_20261103/trials/full_control35k'
original = root/'runs/fd_simlpe_h36m/full_seed888'
free = root/'experiments/fd_validation_20261027_recovery01/trials/free_control35k/workspace/runs/fd_simlpe_h36m/full_seed888'
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
def save(path, data):
    path.write_text(json.dumps(data,indent=2),encoding='utf-8')

def prepare():
    reference_config=read(original/'config.json')
    differences={k for k,v in read(free/'config.json').items() if v!=reference_config.get(k)}
    assert differences <= {'data_root','output_dir','device','mode'} and read(free/'config.json')['mode']=='free_control'
    save(suite/'reused_runs.json',{k:{'run':str(p.relative_to(root)),'best':read(p/'best.json'),'checkpoint_sha256':digest(p/read(p/'best.json')['checkpoint']),'config':read(p/'config.json'),'environment':read(p/'environment.json')} for k,p in [('D00',free),('D11_old',original),('D11_local',reference/'workspace/runs/full_control35k')]})
    for mode in ('damping','potential','lie'):
        trial=suite/'trials'/mode
        ws=trial/'workspace'; ws.mkdir(parents=True,exist_ok=False)
        for p in (reference/'workspace').rglob('*.py'):
            rel=p.relative_to(reference/'workspace')
            if rel.parts[0] in ('exps','lib','tests'):
                dst=ws/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
        cfg=dict(reference_config,mode=mode,data_root=str(root/'data'),device='cuda',output_dir='runs/'+mode)
        save(trial/'config.json',cfg)
        trainer=ws/'exps/fd_simlpe_h36m/train.py'
        old=trainer.read_text()
        anchor='            optimizer.step()'
        assert old.count(anchor)==1
        trainer.write_text(old.replace(anchor,'''            if iteration == 1 or iteration % 500 == 0:
                from diagnosis_stats import record
                record(output, model, result, history, totals, iteration)
'''+anchor))
        shutil.copy2(suite/'diagnosis_stats.py',trainer.parent/'diagnosis_stats.py')
        (trial/'changes.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),trainer.read_text().splitlines(True),fromfile='original/train.py',tofile='trial/train.py')))
        save(trial/'manifest.json',{str(p.relative_to(trial)):digest(p) for p in trial.rglob('*') if p.is_file()})

if __name__=='__main__': prepare()

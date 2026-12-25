import json, shutil, hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
suite=root/'experiments/fd_direction_20261102'
trial=suite/'trials/direction35k'
ws=trial/'workspace'
ws.mkdir(parents=True,exist_ok=False)
for folder in ('lib','exps','tests'):
    for p in (root/folder).rglob('*.py'):
        dest=ws/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
source=root/'runs/fd_simlpe_h36m/full_seed888/source'
for p in source.rglob('*.py'):
    dest=ws/p.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
def save(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf-8')
save(suite/'original_hashes.json',{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*.py') if 'experiments' not in p.parts and '.runtime_fd' not in p.parts})
loss=ws/'lib/losses/fd_losses.py'
original=loss.read_text();(trial/'fd_losses_before.py').write_text(original)
addition='''    direction = xyz*0
    if config.get('lambda_direction', 0):
        from lib.geometry.skeleton import h36m_skeleton
        parents, children = zip(*h36m_skeleton().edges)
        bones = target[:, :, children]-target[:, :, parents]
        lengths = bones.norm(dim=-1)
        truth = bones/lengths.clamp_min(1e-8)[..., None]
        valid = outputs['aux']['edge_valid'][:, None] & (lengths > 1e-8)
        cosine = (outputs['aux']['u']*truth).sum(-1).clamp(-1, 1)
        direction = ((1-cosine)*valid).sum()/valid.sum().clamp_min(1)
    total = total+config.get('lambda_direction', 0)*direction
'''
original=original.replace("    return total,",addition+"    return total,").replace("'total': total}","'direction': direction, 'total': total}")
loss.write_text(original)
cfg=json.loads((root/'runs/fd_simlpe_h36m/full_seed888/config.json').read_text())
cfg.update(data_root=str(root/'data'),output_dir='runs/direction35k',device='cuda',lambda_direction=0.1)
save(trial/'config.json',cfg)
old=root/'experiments/fd_diagnosis_20261029_v2'
for name in ('run_queue.py','smoke.py','reference_fd_validation.json','reference_fd_test.json','reference_E2_validation.json','reference_E2_test.json'):
    shutil.copy2(old/name,suite/name)
save(suite/'plan.json',dict(original_run=str(root/'runs/fd_simlpe_h36m/full_seed888'),data_root=str(root/'data'),trials=[dict(name='direction35k',kind='fresh',workspace=str(ws),output=str(ws/cfg['output_dir']),config=str(trial/'config.json'),target=35000)]))
save(trial/'code_manifest.json',{str(p.relative_to(ws)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ws.rglob('*.py')})
(suite/'README.md').write_text('''# Bone direction supervision, 2026-11-02
Independent full FD source snapshot with only a masked 1-cosine direction loss added.
Fresh seed888, 35k, batch32 x8, unchanged S11 selection and S5 reporting.
Initial coefficient 0.1 m per unit direction loss; verify training-only gradient scales before launch.
All code is archived in trials/direction35k/workspace, with SHA256 manifest and original loss copy.
No automatic additional trials. Stop on failure. Hardware/environment differ from the original machine.
''')
print(suite)

import json, shutil, hashlib, difflib
from pathlib import Path
suite=Path(__file__).resolve().parent
root=suite.parents[1]
def save(p,v): p.write_text(json.dumps(v,indent=2),encoding='utf-8')
old=root/'experiments/fd_direction_20261102'
for name in ('run_queue.py','smoke.py','reference_fd_validation.json','reference_fd_test.json','reference_E2_validation.json','reference_E2_test.json'):
    shutil.copy2(old/name,suite/name)
trials=[]
for name,chain in [('full_control35k',False),('chain_control35k',True)]:
    trial=suite/'trials'/name; ws=trial/'workspace'; ws.mkdir(parents=True,exist_ok=False)
    for folder in ('lib','exps','tests'):
        for p in (root/folder).rglob('*.py'):
            dest=ws/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    source=root/'runs/fd_simlpe_h36m/full_seed888/source'
    for p in source.rglob('*.py'):
        dest=ws/p.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    cfg=json.loads((root/'runs/fd_simlpe_h36m/full_seed888/config.json').read_text())
    cfg.update(data_root=str(root/'data'),device='cuda',output_dir='runs/'+name,chain_control=chain)
    save(trial/'config.json',cfg)
    if chain:
        p=ws/'lib/models/fd_simlpe.py'; before=p.read_text(); after=before
        init='''
        if config.get('chain_control', False):
            # Preserve baseline RNG stream and initialization of existing layers.
            with torch.random.fork_rng(devices=[]):
                self.chain_head = nn.Sequential(nn.Linear(60, 32), nn.SiLU(), nn.Linear(32, 30))
                nn.init.zeros_(self.chain_head[-1].weight)
                nn.init.zeros_(self.chain_head[-1].bias)
            adjacency = torch.zeros(self.k, self.k)
            for i, j in self.skeleton.pairs:
                adjacency[i, j] = adjacency[j, i] = 1
            self.register_buffer('chain_adjacency', adjacency)
'''
        after=after.replace('\n    def forward(self, x_obs,',init+'\n    def forward(self, x_obs,')
        update='''        if hasattr(self, 'chain_head'):
            # Only observable neighboring edges; no extra joints or future labels.
            local = torch.cat((encoded['u'][:, -5:], encoded['omega'][:, -5:]*self.dt), -1)
            valid = encoded['edge_valid']
            local = local*valid[:, None, :, None]
            weights = self.chain_adjacency[None]*valid[:, None, :]
            weights = weights/weights.sum(-1, keepdim=True).clamp_min(1)
            neighbor = torch.einsum('bij,btjc->btic', weights, local)
            features = torch.cat((local, neighbor), -1).permute(0, 2, 1, 3).flatten(2)
            correction = self.chain_head(features).reshape(b, self.k, 10, 3).permute(0, 2, 1, 3)
            controls = controls + correction[:, :horizon]
'''
        after=after.replace('        root_delta =',update+'        root_delta =')
        p.write_text(after)
        (trial/'changes.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='full/fd_simlpe.py',tofile='chain/fd_simlpe.py')))
    save(trial/'code_manifest.json',{str(p.relative_to(ws)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ws.rglob('*.py')})
    trials.append(dict(name=name,kind='fresh',workspace=str(ws),output=str(ws/cfg['output_dir']),config=str(trial/'config.json'),target=35000))
save(suite/'plan.json',dict(original_run=str(root/'runs/fd_simlpe_h36m/full_seed888'),data_root=str(root/'data'),trials=trials))
save(suite/'original_hashes.json',{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*.py') if 'experiments' not in p.parts and '.runtime_fd' not in p.parts})
(suite/'README.md').write_text('''# Full FD versus bone-chain control correction
Two sequential fresh seed888 runs, 35000 updates each. All original FD losses, damping, potential, integration and fixed-length reconstruction retained.
Chain correction: shared 60->32->30 MLP on five historical frames of own and valid neighboring bone directions/angular increments. Output is 10 future angular-acceleration corrections. Final layer zero-initialized. Added 2942 parameters. No XYZ bypass.
Identical original-layer initialization and RNG stream. Same environment, batch32 x8, S11 selection, S5 reporting. Each trial is archived with all Python source, hashes, source snapshot, checkpoints and logs. Failure stops queue; no additional automatic experiments.
This round does not add direction loss, change control units, or implement rollout training. Gradient diagnostics are observational, not a claim of proven scale failure.
''',encoding='utf-8')

import json, shutil, hashlib, difflib
from pathlib import Path
S=Path(__file__).resolve().parent
ROOT=S.parents[1]
T=ROOT/'experiments/fd_tuning_20261115/template'
aux='''import torch
from torch import nn

class AuxiliaryBranch(nn.Module):
    def __init__(self, kind, skeleton, hidden):
        super().__init__()
        self.kind=kind
        self.k=len(skeleton.edges)
        if kind=='gcn':
            a=torch.eye(self.k)
            for i,j in skeleton.pairs: a[i,j]=a[j,i]=1
            degree=a.sum(-1).rsqrt()
            self.register_buffer('adj',degree[:,None]*a*degree[None,:])
            self.node=nn.Linear(6,16)
            self.message=nn.Linear(16,16,bias=False)
            self.output=nn.Linear(self.k*16,hidden)
        elif kind=='cnn':
            dim=6*self.k+3*len(skeleton.roots)
            self.depthwise=nn.Conv1d(dim,dim,3,padding=1,groups=dim)
            self.output=nn.Conv1d(dim,hidden,1)
        else: raise ValueError(kind)
        nn.init.normal_(self.output.weight,std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(self, encoded):
        if self.kind=='gcn':
            mask=encoded['edge_valid'][:,None,:,None]
            x=torch.cat((encoded['u'],encoded['omega']*.04),-1)*mask
            h=self.node(x)*mask
            h=(h+torch.nn.functional.silu(self.message(torch.matmul(self.adj,h))))*mask
            return self.output(h.flatten(2))
        x=encoded['features'].transpose(1,2)
        return self.output(torch.nn.functional.silu(self.depthwise(x))).transpose(1,2)
'''
for name,kind in [('A_gcn_304','gcn'),('B_cnn_304','cnn')]:
    trial=S/name; ws=trial/'workspace'
    if trial.exists(): raise FileExistsError(trial)
    for folder in ('lib','exps','tests'):
        shutil.copytree(T/folder,ws/folder,ignore=shutil.ignore_patterns('__pycache__'))
    model=ws/'lib/models/fd_simlpe.py'
    old=model.read_text()
    new=old.replace('def forward(self, x, horizon):','def forward(self, x, horizon, auxiliary=None):',1)
    new=new.replace('x = self.motion_fc_in(x).transpose(1, 2)','x = self.motion_fc_in(x)\n        if auxiliary is not None:\n            x = x + torch.matmul(self.dct, auxiliary)\n        x = x.transpose(1, 2)',1)
    marker='    def forward(self, x_obs, horizon=None, observed_context=None):'
    new=new.replace(marker,"        if config.get('auxiliary_branch'):\n            from lib.models.fd_auxiliary import AuxiliaryBranch\n            with torch.random.fork_rng(devices=[]):\n                torch.manual_seed(config.get('seed_init', config['seed'])+7301)\n                self.auxiliary = AuxiliaryBranch(config['auxiliary_branch'], self.skeleton, config['hidden_dim'])\n\n"+marker)
    new=new.replace("out = self.backbone(encoded['features'], horizon)","auxiliary = self.auxiliary(encoded) if hasattr(self, 'auxiliary') else None\n            out = self.backbone(encoded['features'], horizon, auxiliary)")
    model.write_text(new)
    (ws/'lib/models/fd_auxiliary.py').write_text(aux)
    cfg=json.loads((ROOT/'experiments/fd_tuning_20261115/base_config.json').read_text())
    cfg.update(mode='full',auxiliary_branch=kind,iterations=35000)
    (trial/'config.json').write_text(json.dumps(cfg,indent=2))
    (trial/'changes.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='baseline',tofile=name)))
    (trial/'source_manifest.json').write_text(json.dumps({str(p.relative_to(ws)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ws.rglob('*') if p.is_file()},indent=2))
(S/'registration.md').write_text('''# A/B independent parallel trials — 2026-11-18
Both full FD; seed/init/data/augmentation 304; 35000 updates; batch32 accumulation8; original LR and losses. S11 every5000; no S5 selection.
A: 17-node fixed normalized skeleton adjacency, one residual GCN, 16 channels; B: temporal depthwise kernel3 plus pointwise projection.
Both: additive fusion of DCT(auxiliary time features) with original FC(DCT(features)); hidden66 and 48-layer backbone unchanged.
Shared base initialization preserved using fork_rng for auxiliary construction. Nonzero small auxiliary output initialization. Source copies, hashes, configs, RNG, training/validation logs and all 5000-update checkpoints retained.
Data fps25 (omega*0.04). These runs are candidates, not evidence of improvement. Second seeds and formal S5 require subsequent stage decisions.
''',encoding='utf8')
print('prepared',S)

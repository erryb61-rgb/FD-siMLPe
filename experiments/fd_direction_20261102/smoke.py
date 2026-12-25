import sys,json,hashlib
from pathlib import Path
trial=Path(sys.argv[1]).resolve()
root=trial/'workspace'
sys.path[:0]=[str(root),str(root/'lib'),str(root/'exps/fd_simlpe_h36m')]
import torch
from common import seed_all
from lib.models.fd_simlpe import FDSiMLPe,rollout
from lib.datasets.fd_h36m import FDH36M,annotation_dir,ReplayBatchSampler
from lib.geometry.skeleton import JOINTS
from lib.losses.fd_losses import fd_loss
cfg=json.loads((trial/'config.json').read_text())
seed_all(cfg['seed']); torch.set_num_threads(2)
helper=object.__new__(FDH36M)
seq=helper._preprocess(str(annotation_dir(cfg['data_root'])/'S1/walking_1.txt'))/1000
windows=torch.stack([seq[i:i+60,JOINTS] for i in range(32)])
x,y=windows[:,:50].cuda(),windows[:,50:].cuda()
model=FDSiMLPe(cfg).cuda()
report={'trial':trial.name,'status':'testing','gpu':torch.cuda.get_device_name(0),'parameters':sum(p.numel() for p in model.parameters())}
if trial.name=='extend50k':
    checkpoint=torch.load(root/cfg['output_dir']/'model-iter-35000.pth',map_location='cpu',weights_only=False)
    for rel,expected in checkpoint['source_sha256'].items():
        assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==expected,rel
    model.load_state_dict(checkpoint['model'],strict=True)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    assert len(optimizer.state)>0
    sampler=ReplayBatchSampler(256,32,888);sampler.load_state_dict(checkpoint['sampler'])
    assert sampler.cursor==checkpoint['sampler']['cursor']
    report['restored_iteration']=checkpoint['iteration']
    report['optimizer_states']=len(optimizer.state)
if cfg.get('omega_history'):
    reference=FDSiMLPe(dict(cfg,omega_history=0)).cuda()
    reference.load_state_dict({k:v for k,v in model.state_dict().items() if not k.startswith('omega_correction.')},strict=True)
    with torch.no_grad():
        torch.testing.assert_close(model(x[:2])['xyz'],reference(x[:2])['xyz'],rtol=0,atol=0)
    report['zero_correction_equals_full']=True
    del reference
torch.cuda.reset_peak_memory_stats()
model.zero_grad(set_to_none=True)
for _ in range(8):
    result=model(x)
    assert result['xyz'].shape==(32,10,22,3)
    loss,_=fd_loss(result,y,cfg)
    assert torch.isfinite(loss)
    (loss/8).backward()
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
assert model.backbone.motion_fc_out.weight.grad.norm() > 0
if cfg.get('omega_history'):
    grad=model.omega_correction[-1].weight.grad.norm().item()
    assert grad>0
    report['correction_output_gradient_norm']=grad
if cfg['mode'] in ('free_control','velocity_residual'):
    assert result['aux']['damping'].abs().max()==0
    assert result['aux']['kappa'].abs().max()==0
with torch.no_grad():
    pred,_=rollout(model,x[:2],25)
assert pred.shape==(2,25,22,3) and torch.isfinite(pred).all()
parents,children=zip(*model.skeleton.edges)
lengths=(x[:2,:,children]-x[:2,:,parents]).norm(dim=-1).sort(dim=1,stable=True).values[:,24]
actual=(pred[:,:,children]-pred[:,:,parents]).norm(dim=-1)
torch.testing.assert_close(actual,lengths[:,None].expand_as(actual),atol=1e-6,rtol=1e-5)
report.update(status='passed',forward_shape=list(result['xyz'].shape),rollout_shape=list(pred.shape),accumulation_steps=8,optimizer_updates=0,peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20)
(trial/'smoke.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report),flush=True)

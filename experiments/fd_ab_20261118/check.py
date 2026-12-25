import sys,json,hashlib
from pathlib import Path
trial=Path(sys.argv[1]).resolve(); ws=trial/'workspace'
sys.path.insert(0,str(ws)); sys.path.insert(0,str(ws/'lib'))
import torch
from lib.models.fd_simlpe import FDSiMLPe,rollout
from lib.datasets.fd_h36m import FDH36M
from lib.losses.fd_losses import fd_loss
cfg=json.loads((trial/'config.json').read_text())
torch.set_num_threads(2)
torch.manual_seed(304); model=FDSiMLPe(cfg).cuda()
plain=dict(cfg);plain.pop('auxiliary_branch')
torch.manual_seed(304);base=FDSiMLPe(plain).cuda()
for k,v in base.state_dict().items(): assert torch.equal(v,model.state_dict()[k]),k
data=FDH36M(Path(cfg['data_root']),'train',50,10,False)
x,y,_=data[0];x=x[None].cuda();y=y[None].cuda()
branch=model.auxiliary;del model.auxiliary
assert torch.equal(model(x)['xyz'],base(x)['xyz'])
model.auxiliary=branch
result=model(x);loss,_=fd_loss(result,y,cfg);loss.backward()
grads={n:float(p.grad.norm()) for n,p in branch.named_parameters()}
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in branch.parameters())
assert all(v>0 for v in grads.values()),grads
with torch.no_grad():
    prediction,_=rollout(model,x,25)
assert prediction.shape==(1,25,22,3) and torch.isfinite(prediction).all()
opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']);opt.step()
torch.save({'model':model.state_dict(),'optimizer':opt.state_dict()},trial/'preflight_checkpoint.pth')
copy=FDSiMLPe(cfg).cuda();copy.load_state_dict(torch.load(trial/'preflight_checkpoint.pth',weights_only=False)['model'])
with torch.no_grad(): assert torch.equal(copy(x)['xyz'],model(x)['xyz'])
out=dict(passed=True,loss=float(loss),auxiliary_grad_norms=grads,parameters=sum(p.numel() for p in model.parameters()),peak_memory_bytes=torch.cuda.max_memory_allocated(),base_initialization_identical=True,disabled_branch_exact=True,rollout25=True,checkpoint_roundtrip=True)
(trial/'preflight.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out))


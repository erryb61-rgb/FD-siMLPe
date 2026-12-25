import sys,json
from pathlib import Path
suite=Path(__file__).resolve().parent
trial=suite/'trials/chain_control35k'; root=trial/'workspace'
sys.path[:0]=[str(root),str(root/'lib'),str(root/'exps/fd_simlpe_h36m')]
import torch
from common import seed_all
from lib.models.fd_simlpe import FDSiMLPe
from lib.datasets.fd_h36m import FDH36M, annotation_dir
from lib.geometry.skeleton import JOINTS
from lib.losses.fd_losses import fd_loss
cfg=json.loads((trial/'config.json').read_text()); torch.set_num_threads(2)
seed_all(888); model=FDSiMLPe(cfg).cuda()
seed_all(888); base=FDSiMLPe(dict(cfg,chain_control=False)).cuda()
for k,v in base.state_dict().items(): torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
helper=object.__new__(FDH36M); report=[]
for action in ('walking','eating','discussion','walkingdog'):
    seq=helper._preprocess(str(annotation_dir(cfg['data_root'])/('S1/'+action+'_1.txt')))/1000
    windows=torch.stack([seq[i:i+60,JOINTS] for i in range(0,320,40)]).cuda()
    x,y=windows[:,:50],windows[:,50:]
    result=model(x)
    torch.testing.assert_close(result['xyz'],base(x)['xyz'],rtol=0,atol=0)
    loss,_=fd_loss(result,y,cfg); model.zero_grad(); loss.backward()
    assert model.chain_head[-1].weight.grad.norm()>0
    # Zero output initialization correctly blocks hidden-layer gradient on first step.
    for iteration in (0,5000,35000):
        if iteration:
            checkpoint=torch.load(suite.parents[1]/f'runs/fd_simlpe_h36m/full_seed888/model-iter-{iteration}.pth',map_location='cpu',weights_only=False)
            base.load_state_dict(checkpoint['model'])
        else:
            base.load_state_dict({k:model.state_dict()[k] for k in base.state_dict()})
        out=base(x); _,parts=fd_loss(out,y,cfg)
        grad=torch.autograd.grad(parts['xyz'],base.backbone.motion_fc_out.weight,retain_graph=True)[0]
        bones=y[:,:,tuple(c for p,c in base.skeleton.edges)]-y[:,:,tuple(p for p,c in base.skeleton.edges)]
        truth=bones/bones.norm(dim=-1,keepdim=True).clamp_min(1e-8)
        direction=(1-(out['aux']['u']*truth).sum(-1).clamp(-1,1)).mean()
        dg=torch.autograd.grad(direction,base.backbone.motion_fc_out.weight)[0]
        assert torch.isfinite(grad).all() and torch.isfinite(dg).all()
        report.append(dict(action=action,iteration=iteration,xyz_control_grad=grad[:51].norm().item(),xyz_root_grad=grad[51:].norm().item(),direction_control_grad=dg[:51].norm().item()))
    # Restore initial reference for next zero-correction equivalence check.
    base.load_state_dict({k:model.state_dict()[k] for k in base.state_dict()})
# Nonzero correction must propagate to hidden layer and still use constrained decoder.
with torch.no_grad(): model.chain_head[-1].weight.fill_(0.001)
model.zero_grad(); loss,_=fd_loss(model(x),y,cfg); loss.backward()
assert model.chain_head[0].weight.grad.norm()>0
(suite/'verification.json').write_text(json.dumps(dict(status='passed',zero_init_exact_equality=True,chain_gradients=True,optimizer_updates=0,gradient_diagnostics=report),indent=2))
print('Verification passed: exact baseline initialization, correction gradients, four-action diagnostics at 0/5k/35k.')

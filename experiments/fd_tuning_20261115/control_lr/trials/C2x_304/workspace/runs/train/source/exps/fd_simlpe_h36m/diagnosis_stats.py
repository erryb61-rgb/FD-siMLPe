import json
import torch
from lib.models.fd_dynamics import potential
from lib.geometry.so3 import tangent

def output_gradient(model):
    layer = model.backbone.motion_fc_out
    if hasattr(layer, 'control'):
        return torch.sqrt(layer.control.weight.grad.square().sum()+layer.roots.weight.grad.square().sum()).item()
    return layer.weight.grad.norm().item()

@torch.no_grad()
def record(output, model, result, history, losses, iteration):
    if model.mode == 'baseline':
        row = dict(iteration=iteration, losses=losses, output_grad_norm=float(model.backbone.motion_fc_out.weight.grad.norm()))
        with (output/'gradient_dynamics_stats.jsonl').open('a') as f:
            f.write(json.dumps(row, allow_nan=False)+chr(10))
        return
    aux=result['aux']
    raw=aux['controls_raw']
    encoded=model.encoder(history.to(raw.device))
    previous=torch.cat((encoded['u'][:,-1:],aux['u'][:,:-1]),1)
    row=dict(iteration=iteration,losses=losses,mean_d=aux['damping'].mean().item(),mean_kappa=aux['kappa'].mean().item(),
             mean_c=aux['preferred_cos'].mean().item(),output_grad_norm=output_gradient(model))
    if 'omega' in aux:
        before=torch.cat((encoded['omega'][:,-1:],aux['omega'][:,:-1]),1)
        coupling=[]
        for u in previous.unbind(1):
            _,g=potential(u,aux['kappa'],aux['preferred_cos'],model.skeleton.pairs)
            coupling.append(torch.linalg.cross(u,g).norm(dim=-1).mean())
        projected=tangent(raw,previous)
        head=model.dynamics_head.net[-1].weight
        row.update(projected_drive=projected.norm(dim=-1).mean().item(),removed_drive=(raw-projected).norm(dim=-1).mean().item(),
                   coupling_torque=torch.stack(coupling).mean().item(),damping_torque=(before.norm(dim=-1)*aux['damping'][:,None]).mean().item(),
                   head_grad_norms=[x.norm().item() for x in head.grad.split((model.k,model.e if hasattr(model,'e') else len(model.skeleton.pairs),len(model.skeleton.pairs)))])
    else:
        angles=raw.norm(dim=-1).flatten()
        row['rotation_increment_rad_p10_p50_p90']=torch.quantile(angles,angles.new_tensor([.1,.5,.9])).tolist()
    with (output/'gradient_dynamics_stats.jsonl').open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')


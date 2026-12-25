import json
import torch

def groups(model):
    w=model.backbone.motion_fc_out.weight
    b=model.backbone.motion_fc_out.bias
    if model.mode=="baseline":return {"xyz":[w,b]}
    return {"control":[w[:3*model.k],b[:3*model.k]],
            "roots":[w[3*model.k:],b[3*model.k:]],
            "history_head":list(model.dynamics_head.parameters())}

@torch.no_grad()
def snapshot(model):
    return {k:[v.detach().clone() for v in values] for k,values in groups(model).items()}

@torch.no_grad()
def updates(output,model,before,iteration):
    row={"iteration":iteration,"branches":{}}
    for name,values in groups(model).items():
        norm=torch.sqrt(sum(v.square().sum() for v in before[name]))
        delta=torch.sqrt(sum((v-p).square().sum() for v,p in zip(values,before[name])))
        row["branches"][name]={"parameter_norm":float(norm),"update_norm":float(delta),"relative_update":float(delta/norm.clamp_min(1e-12))}
    with (output/"parameter_updates.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+chr(10))

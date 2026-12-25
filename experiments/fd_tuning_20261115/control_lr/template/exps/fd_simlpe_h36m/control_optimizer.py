import torch

def build_optimizer(model, config):
    layer=model.backbone.motion_fc_out
    if hasattr(layer,"control"):
        control=list(layer.control.parameters())
        control_ids={id(p) for p in control}
        other=[p for p in model.parameters() if id(p) not in control_ids]
        groups=[dict(params=other,lr_multiplier=1.),
                dict(params=control,lr_multiplier=config.get("control_lr_multiplier",1.))]
        for group in groups:group["lr"]=config["learning_rate"]*group["lr_multiplier"]
        return torch.optim.Adam(groups,weight_decay=config["weight_decay"])
    return torch.optim.Adam(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])

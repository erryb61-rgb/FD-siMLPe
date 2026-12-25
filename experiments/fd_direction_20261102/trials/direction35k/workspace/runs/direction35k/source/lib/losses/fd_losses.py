import torch


def fd_loss(outputs, target, config):
    pred = outputs['xyz']
    xyz = (pred-target).norm(dim=-1).mean()
    # Matches original baseline: adjacent FUTURE frames; no added boundary term.
    vel = ((pred[:, 1:]-pred[:, :-1])-(target[:, 1:]-target[:, :-1])).norm(dim=-1).mean()
    if config['velocity_loss_uses_dt']:
        vel = vel*config['fps']
    control = xyz*0
    smooth = xyz*0
    if config['mode'] in ('free_control', 'damping', 'potential', 'full'):
        raw = outputs['aux']['controls_raw']
        mask = outputs['aux']['edge_valid'][:, None]
        control = (raw.square().sum(-1)*mask).sum()/(mask.sum()*raw.shape[1]).clamp_min(1)
        diff = raw[:, 1:]-raw[:, :-1]
        if config['control_smooth_uses_dt']:
            diff = diff*config['fps']
        smooth = (diff.square().sum(-1)*mask).sum()/(mask.sum()*diff.shape[1]).clamp_min(1)
    total = xyz+config['lambda_velocity']*vel+config['lambda_control']*control+config['lambda_control_smooth']*smooth
    direction = xyz*0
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
    return total, {'xyz': xyz, 'velocity': vel, 'control': control, 'control_smooth': smooth, 'direction': direction, 'total': total}

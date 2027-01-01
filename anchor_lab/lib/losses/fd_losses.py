import torch


def triple_branch_labels(config):
    third = config.get('third_branch_input', 'acceleration')
    return ('geometry', 'velocity', 'velocity_copy' if third == 'velocity' else third)


def fd_loss(outputs, target, config):
    if 'branch_hypotheses' in outputs:
        pred = outputs['xyz']
        xyz = (pred-target).norm(dim=-1).mean()
        if 'alpha' in config and config.get('anchor') == 'C2':
            # C2T1: fused position only, one-based frames, no weight normalization.
            t = torch.arange(1, pred.size(1)+1, device=pred.device, dtype=pred.dtype)
            weights = 1 + config['alpha'] * (t / pred.size(1)).square()
            xyz = ((pred-target).norm(dim=-1).mean(-1)*weights).mean()
        if config.get('rollout_train') and config.get('long_horizon_alpha', 1.0) > 0:
            weights = pred.new_ones(pred.shape[1])
            alpha = config.get('long_horizon_alpha', 1.0)
            weights[10:20] = 1 + alpha
            weights[20:25] = 1 + 2*alpha
            xyz = ((pred-target).norm(dim=-1).mean(-1)*weights).mean()
        vel = ((pred[:, 1:]-pred[:, :-1])-(target[:, 1:]-target[:, :-1])).norm(dim=-1).mean() if target.shape[1] > 1 else xyz*0
        if config['velocity_loss_uses_dt']:
            vel = vel*config['fps']
        wta_losses = [(h-target[:, None]).norm(dim=-1).mean((2,3)).min(1).values.mean()
                      for h in outputs['branch_hypotheses']]
        branch_wta = sum(wta_losses)
        if config.get('triple_branch', False):
            # Keep the total auxiliary weight equal to that of the two-branch baseline.
            branch_wta = branch_wta * (2 / len(wta_losses))
        total = xyz + config['lambda_velocity']*vel + config.get('lambda_branch_wta', .1)*branch_wta
        if 'anchor_penalty' in outputs:
            total = total + config.get('lambda_delta', .001)*outputs['anchor_penalty']
        if 'xyz_plain' in outputs:   # hybrid: keep both branches individually accurate
            total = total + config.get('lambda_xyz_branch', .3)*(
                (outputs['xyz_plain']-target).norm(dim=-1).mean()+(outputs['xyz_lie']-target).norm(dim=-1).mean())
        parts = dict(xyz=xyz, velocity=vel, branch_wta=branch_wta, total=total)
        if config.get('anchor'):
            parts.update({k:v for k,v in outputs['aux'].items() if k != 'fusion_weight'})
        if config.get('triple_branch', False):
            weights = outputs['gate_weights'].mean(dim=0)
            for index, label in enumerate(triple_branch_labels(config)):
                parts[f'wta_{label}'] = wta_losses[index]
                parts[f'gate_{label}'] = weights[index]
        else:
            parts['fusion_weight'] = outputs['fusion_weight'].squeeze()
        return total, parts
    if 'xyz_hypotheses' in outputs:
        return multi_hypothesis_loss(outputs, target, config)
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
    return total, {'xyz': xyz, 'velocity': vel, 'control': control, 'control_smooth': smooth, 'total': total}


def multi_hypothesis_loss(outputs, target, config):
    hypotheses = outputs['xyz_hypotheses']
    frame_errors = (hypotheses-target[:, None]).norm(dim=-1).mean(-1)
    weighting = config.get('temporal_weight', 'none')
    weights = torch.arange(1,target.shape[1]+1,device=target.device,dtype=target.dtype)
    if weighting == 'none':
        errors = (hypotheses-target[:, None]).norm(dim=-1).mean((2, 3))
    else:
        if weighting == 'exp':
            weights = torch.exp(weights/config['fps']/config.get('temporal_tau', .5))
        elif weighting != 'linear':
            raise ValueError(weighting)
        errors = (frame_errors*weights).sum(-1)/weights.sum()
    winner = errors.argmin(1)
    batch = torch.arange(len(target), device=target.device)
    xyz = errors[batch, winner].mean()
    pred = hypotheses[batch, winner] if config.get('wta_on_velocity', False) else outputs['xyz']
    if config.get('wta_mode', 'hard') == 'soft':
        temperature = config.get('wta_temperature', 1.0)
        if temperature <= 0:
            raise ValueError('wta_temperature must be positive')
        soft_weights = torch.softmax(-errors / temperature, dim=1)
        xyz = (soft_weights * errors).sum(1).mean()
        pred = (soft_weights[:, :, None, None, None] * hypotheses).sum(1)
    elif config.get('wta_mode', 'hard') != 'hard':
        raise ValueError('Unknown wta_mode')
    vel = ((pred[:, 1:]-pred[:, :-1])-(target[:, 1:]-target[:, :-1])).norm(dim=-1).mean() if target.shape[1] > 1 else xyz*0
    if config['velocity_loss_uses_dt']:
        vel = vel*config['fps']
    raw = outputs['aux']['controls_hypotheses'][batch, winner]
    mask = outputs['aux']['edge_valid'][:, None]
    control = (raw.square().sum(-1)*mask).sum()/(mask.sum()*raw.shape[1]).clamp_min(1)
    diff = raw[:, 1:]-raw[:, :-1]
    if config.get('control_smooth_uses_dt', False):
        diff = diff*config['fps']
    smooth = (diff.square().sum(-1)*mask).sum()/(mask.sum()*diff.shape[1]).clamp_min(1)
    # Bounded hinge avoids rewarding arbitrarily distant hypotheses.
    diversity = xyz*0
    if hypotheses.shape[1] > 1 and config.get('lambda_diversity', 0):
        if config.get('diversity_mode','hinge') == 'negative_variance':
            diversity = -(hypotheses-hypotheses.mean(1,keepdim=True)).square().sum(-1).mean()
        else:
            pairs = torch.triu_indices(hypotheses.shape[1], hypotheses.shape[1], 1, device=target.device)
            distance = (hypotheses[:, pairs[0]]-hypotheses[:, pairs[1]]).norm(dim=-1).mean((2,3))
            diversity = (config.get('diversity_margin', .01)-distance).clamp_min(0).mean()
    total = xyz+config['lambda_velocity']*vel+config['lambda_control']*control+config['lambda_control_smooth']*smooth+config.get('lambda_diversity', 0)*diversity
    return total, dict(xyz=xyz, velocity=vel, control=control, control_smooth=smooth,
                       diversity=diversity, hypothesis_variance=hypotheses.var(1, unbiased=False).mean(), total=total)

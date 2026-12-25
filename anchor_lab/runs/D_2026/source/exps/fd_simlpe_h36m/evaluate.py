import time
import torch
from lib.models.fd_simlpe import rollout
from lib.geometry.skeleton import JOINTS
from lib.datasets.fd_h36m import ACTIONS
from lib.losses.fd_losses import triple_branch_labels

TIMES = (80, 160, 320, 400, 560, 720, 880, 1000)
FRAMES = (1, 3, 7, 9, 13, 17, 21, 24)


@torch.no_grad()
def evaluate(model, loader, device, aggregate='mean'):
    was_training = model.training
    model.eval()
    sums = torch.zeros(15, 25, dtype=torch.float64)
    counts = torch.zeros(15, dtype=torch.float64)
    diagnostics, total_samples, elapsed = {}, 0, 0.
    variance_sums = torch.zeros(15, 25, dtype=torch.float64)
    has_hypotheses = False
    decomposition = {}
    gate_diagnostics = {}
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    for history, target, actions in loader:
        history = history[:, :, JOINTS].to(device)
        target = target.to(device)
        if str(device).startswith('cuda'):
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        pred, aux_list = rollout(model, history, 25, aggregate=aggregate)
        if str(device).startswith('cuda'):
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter()-start
        if model.config.get('triple_branch', False) and not gate_diagnostics:
            # The learned gate is indexed by forecast step and shared by all examples.
            gates = torch.cat([aux['gate_weights'] for aux in aux_list], dim=0)
            gate_diagnostics = dict(gate_branch_order=list(triple_branch_labels(model.config)),
                                    gate_weights_by_frame=gates.cpu().tolist())
        if not torch.isfinite(pred).all():
            raise FloatingPointError('Nonfinite evaluation prediction')
        # EXACT legacy score: fill 32-joint target array, then copy redundant joints.
        filled = target.clone()
        filled[:, :, JOINTS] = pred
        filled[:, :, [16, 20, 23, 24, 28, 31]] = filled[:, :, [13, 19, 22, 13, 27, 30]]
        error = (filled-target).norm(dim=-1).mean(-1)*1000
        detail = {}
        if aux_list and 'xyz_hypotheses' in aux_list[0]:
            h = torch.cat([a['xyz_hypotheses'] for a in aux_list], 2)
            def score(x):
                full = target.clone()
                full[:,:,JOINTS] = x
                full[:,:,[16,20,23,24,28,31]] = full[:,:,[13,19,22,13,27,30]]
                return (full-target).norm(dim=-1).mean(-1)*1000
            per_hyp = torch.stack([score(x) for x in h.unbind(1)],1)
            detail['per_hypothesis_mpjpe_mm'] = per_hyp
            detail['mean_mpjpe_mm'] = score(h.mean(1))
            # Oracle selects one head per sample over the entire 25-frame trajectory.
            idx = per_hyp.mean(-1).argmin(1)
            detail['best_hypothesis_mpjpe_mm'] = per_hyp[torch.arange(len(h),device=h.device),idx]
            pairs = torch.triu_indices(h.shape[1],h.shape[1],1,device=h.device)
            detail['hypothesis_pairwise_dist_mm'] = ((h[:,pairs[0]]-h[:,pairs[1]]).norm(dim=-1).mean((1,3))*1000
                                                       if pairs.shape[1] else h.new_zeros(len(h),25))
            detail['delta_omega_norm_by_frame'] = torch.cat([a['delta_omega_norm'] for a in aux_list],2).mean((1,3))
        for action in actions.unique():
            selector = actions == action
            sums[action] += error[selector.to(device)].double().sum(0).cpu()
            counts[action] += selector.sum()
            for key, value in detail.items():
                if key not in decomposition:
                    decomposition[key] = torch.zeros(15,*value.shape[1:],dtype=torch.float64)
                decomposition[key][action] += value[selector.to(device)].double().sum(0).cpu()
            if aux_list and 'hypothesis_variance' in aux_list[0]:
                has_hypotheses = True
                variance = torch.cat([a['hypothesis_variance'] for a in aux_list], 1)
                variance_sums[action] += variance[selector.to(device)].double().sum(0).cpu()
        b = len(history)
        total_samples += b
        def add(name, value):
            diagnostics[name] = diagnostics.get(name, 0.)+float(value)*b
        selected_gt = target[:, :, JOINTS]
        if aux_list and 'fusion_weight' in aux_list[0]:
            add('fusion_weight', aux_list[0]['fusion_weight'])
        if model.config.get('anchor'):
            for key in aux_list[0]:
                if key != 'fusion_weight':
                    add(key, sum(a[key]*n for a,n in zip(aux_list,(10,10,5)))/25)
        add('selected22_mpjpe_mm', (pred-selected_gt).norm(dim=-1).mean()*1000)
        add('xyz_velocity_error_m_per_s', ((pred[:, 1:]-pred[:, :-1])-(selected_gt[:, 1:]-selected_gt[:, :-1])).norm(dim=-1).mean()*model.config['fps'])
        ends = [JOINTS.index(j) for j in (5, 10, 21, 22, 29, 30)]
        add('hand_foot_error_mm', (pred[:, :, ends]-selected_gt[:, :, ends]).norm(dim=-1).mean()*1000)
        parents, children = zip(*model.skeleton.edges)
        observed_lengths = (history[:, :, children]-history[:, :, parents]).norm(dim=-1)
        lengths = observed_lengths.sort(dim=1, stable=True).values[:, (history.shape[1]-1)//2]
        length_error = ((pred[:, :, children]-pred[:, :, parents]).norm(dim=-1)-lengths[:, None]).abs()
        valid = lengths > 1e-7
        add('modeled_edge_length_error_mm', (length_error*valid[:, None]).sum()/(valid.sum()*25).clamp_min(1)*1000)
        # Block means are horizon-weighted (10,10,5), not three equal weights.
        for key in ('energy_residual', 'active_power', 'damping_power', 'projected_control', 'removed_control',
                    'invalid_edge_fraction', 'ambiguous_increment_fraction', 'damping', 'kappa'):
            values = [(a[key].float().abs().mean() if key == 'energy_residual' else a[key].float().mean(),
                       a['u'].shape[1]) for a in aux_list if key in a]
            if values:
                add(key, sum(v*n for v,n in values)/sum(n for _,n in values))
        if aux_list and 'history_reconstruction_error' in aux_list[0]:
            add('observed_history_reconstruction_mm', aux_list[0]['history_reconstruction_error']*1000)
            add('raw_control_norm', sum(a['controls_raw'].norm(dim=-1).mean()*a['u'].shape[1]
                                       for a in aux_list)/25)
    if not counts.min() > 0:
        raise ValueError('Evaluation must include all 15 actions')
    per_action = sums/counts[:, None]
    average = per_action.mean(0)
    model.train(was_training)
    decomposed = {}
    for key, value in decomposition.items():
        avg = (value/counts.reshape(15,*([1]*(value.ndim-1)))).mean(0)
        decomposed[key] = (avg if key == 'delta_omega_norm_by_frame' else avg[...,list(FRAMES)]).tolist()
    return dict(time_ms=TIMES, mpjpe_mm=average[list(FRAMES)].tolist(),
                **decomposed, aggregate=aggregate,
                hypothesis_diagnostic_protocol='common aggregate history per block; oracle trajectory-head selection is diagnostic only; pairwise uses selected22; best aggregation uses nearest-to-mean head without labels',
                hypothesis_variance_m2=(variance_sums/counts[:, None]).mean(0)[list(FRAMES)].tolist() if has_hypotheses else None,
                per_action_mm={name: per_action[i, list(FRAMES)].tolist() for i,name in enumerate(ACTIONS)},
                samples_per_action=counts.int().tolist(), protocol='legacy32_fill; single-frame MPJPE; equal action average',
                diagnostics={**{k:v/total_samples for k,v in diagnostics.items()}, **gate_diagnostics},
                parameters=sum(p.numel() for p in model.parameters()),
                milliseconds_per_sample=elapsed*1000/total_samples,
                peak_allocated_mb=torch.cuda.max_memory_allocated(device)/2**20 if str(device).startswith('cuda') else None)

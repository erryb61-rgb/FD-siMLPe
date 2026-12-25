"""Grouped edge backbone and multi-hypothesis Lie decoder. All units are SI."""
import torch
import math
from torch import nn
from exps.baseline_h36m.mlp import MLPblock
from lib.gcn import GraphConvolution
from lib.geometry.so3 import exp_so3, tangent


def velocity_features(x_obs):
    return torch.cat((torch.zeros_like(x_obs[:, :1]), x_obs[:, 1:]-x_obs[:, :-1]), 1).flatten(2)


def acceleration_features(x_obs, smooth=False):
    """Second backward difference in meters per frame squared; two samples lack history."""
    velocity = x_obs[:, 1:] - x_obs[:, :-1]
    acceleration = velocity[:, 1:] - velocity[:, :-1]
    if smooth:
        adjacent_mean = (acceleration[:, :-1] + acceleration[:, 1:]) * .5
        acceleration = torch.cat((acceleration[:, :1], adjacent_mean), dim=1)
    return torch.cat((torch.zeros_like(x_obs[:, :2]), acceleration), dim=1).flatten(2)


class JointVelocityBackbone(nn.Module):
    def __init__(self, config, skeleton, dct):
        super().__init__()
        self.nodes = config.get('branch2_group_nodes', 22)
        self.c = config.get('branch2_c_per_node', 9)
        glob = config.get('branch2_global', 6)
        if self.nodes != 22 or config.get('branch2_input_dim', 66) != 66 or self.nodes*self.c+glob != config['hidden_dim']:
            raise ValueError('Invalid joint velocity dimensions')
        adj = torch.eye(self.nodes)
        for p, c in skeleton.edges:
            adj[p,c] = adj[c,p] = 1
        adj = adj / adj.sum(-1, keepdim=True)
        self.node_in = nn.Linear(3, self.c)
        self.front = nn.ModuleList([MaskedGraph(self.c, adj) for _ in range(config.get('gcn_layers', 1))])
        self.global_in = nn.Linear(66, glob)
        self.blocks = nn.ModuleList([MLPblock(config['hidden_dim'], config['input_length']) for _ in range(config['num_layers'])])
        every = config.get('gcn_every', 1)
        self.mixers = nn.ModuleDict({str(i): MaskedGraph(self.c, adj) for i in range(len(self.blocks)) if every > 0 and (i+1)%every == 0})
        self.motion_fc_out = nn.Linear(config['hidden_dim'], config.get('num_hypotheses', 4)*3*(len(skeleton.edges)+len(skeleton.roots)))
        nn.init.xavier_uniform_(self.motion_fc_out.weight, gain=1e-5)
        nn.init.zeros_(self.motion_fc_out.bias)
        self.register_buffer('dct', dct.clone())

    def forward(self, encoded, horizon):
        capture = encoded.get('capture')
        velocity = encoded['velocity_features']
        mask = torch.ones(velocity.shape[0], self.nodes, dtype=torch.bool, device=velocity.device)
        x = self.node_in(velocity.unflatten(-1, (self.nodes, 3)))
        for layer in self.front:
            x = x + layer(x, mask)
        x = torch.cat((torch.matmul(self.dct, x.flatten(2)),
                       self.global_in(torch.matmul(self.dct, velocity))), -1).transpose(1,2)
        for i, block in enumerate(self.blocks):
            x = block(x)
            if str(i) in self.mixers:
                nodes = x[:, :self.nodes*self.c].transpose(1,2).unflatten(-1, (self.nodes,self.c))
                nodes = nodes + self.mixers[str(i)](nodes, mask)
                x = torch.cat((nodes.flatten(2).transpose(1,2), x[:, self.nodes*self.c:]), 1)
        if capture is not None:
            capture.append(self.dct.T[:horizon] @ x.detach().transpose(1,2))
        return torch.matmul(self.dct.T, self.motion_fc_out(x.transpose(1,2)))[:, :horizon]


class FullLiePlusBackbone(nn.Module):
    def __init__(self, config, skeleton, dct, velocity=False):
        super().__init__()
        self.config, self.skeleton = dict(config), skeleton
        self.k, self.r = len(skeleton.edges), len(skeleton.roots)
        self.dt = 1/config['fps']
        self.backbone = (JointVelocityBackbone if velocity else GroupedBackbone)(config, skeleton, dct)
        if config.get('prior_decay_mode') == 'learnable':
            self.log_prior_tau = nn.Parameter(torch.tensor(math.log(config.get('prior_decay_tau_init', 1000.))))

    def forward(self, encoded, horizon):
        return predict(self, encoded, horizon)


class DualBranchLiePlus(nn.Module):
    def __init__(self, config, skeleton, dct):
        super().__init__()
        self.config = dict(config)
        from lib.geometry.motion_codec import GeometryMotionEncoder
        if config.get('fusion', 'learnable') != 'learnable':
            raise ValueError('Only learnable fusion is supported')
        self.skeleton = skeleton
        self.encoder = GeometryMotionEncoder(skeleton, 1/config['fps'])
        self.b1 = FullLiePlusBackbone(config, skeleton, dct)
        self.b2 = FullLiePlusBackbone(config, skeleton, dct, velocity=True)
        self.fusion_raw = nn.Parameter(torch.zeros(1))

    def forward(self, x_obs, horizon, observed_context=None, condition=None):
        from lib.models.fd_simlpe import project_bone_lengths
        encoded = self.encoder(x_obs, observed_context)
        if condition is None:
            out1 = self.b1(encoded, horizon)
            out2 = self.b2(dict(encoded, velocity_features=velocity_features(x_obs)), horizon)
        else:
            capture = []
            out2 = self.b2(dict(encoded, velocity_features=velocity_features(x_obs), capture=capture), horizon)
            film = condition(capture[0], x_obs, horizon)
            out1 = self.b1(dict(encoded, film=film), horizon)
        w = self.fusion_raw.sigmoid()
        mode = self.config.get('hypothesis_aggregate', 'mean')
        if mode not in ('mean', 'median'):
            raise ValueError(mode)
        if not self.training and mode == 'median':
            # Stable sort implements torch.median's lower median under CUDA determinism.
            means = torch.stack(tuple(o['xyz_hypotheses'].sort(dim=1, stable=True).values[:,
                                (o['xyz_hypotheses'].shape[1]-1)//2] for o in (out1,out2)), 1)
        else:
            means = torch.stack((out1['xyz'], out2['xyz']), 1)
        xyz = project_bone_lengths(w*means[:,0]+(1-w)*means[:,1], self.skeleton, encoded['context']['lengths'])
        # Branch means are diagnostic hypotheses, never a replacement for fused output.
        aux = dict(fusion_weight=w.squeeze())
        if condition is not None:
            for key, val in zip(('edge_gamma','root_gamma','beta_fraction'), film):
                if val is not None:
                    aux[key] = val.detach().abs().mean()
            aux['b1_variance'] = out1['aux']['hypothesis_variance'].detach().mean()
        return dict(xyz=xyz, xyz_hypotheses=means,
                    branch_hypotheses=(out1['xyz_hypotheses'], out2['xyz_hypotheses']),
                    fusion_weight=w, aux=aux, context=encoded['context'])


class TripleBranchLiePlus(nn.Module):
    """One geometry branch and two independent joint branches with per-frame fusion."""
    def __init__(self, config, skeleton, dct):
        super().__init__()
        from lib.geometry.motion_codec import GeometryMotionEncoder
        self.third_branch_input = config.get('third_branch_input', 'acceleration')
        if self.third_branch_input not in ('velocity', 'acceleration'):
            raise ValueError('third_branch_input must be velocity or acceleration')
        self.acceleration_smoothing = config.get('acceleration_smoothing', False)
        if self.acceleration_smoothing and self.third_branch_input != 'acceleration':
            raise ValueError('acceleration_smoothing requires acceleration as the third branch input')
        if config.get('hypothesis_aggregate', 'mean') != 'mean':
            raise ValueError('TripleBranchLiePlus requires mean aggregation within each branch')
        self.skeleton = skeleton
        self.encoder = GeometryMotionEncoder(skeleton, 1/config['fps'])
        self.b1 = FullLiePlusBackbone(config, skeleton, dct)
        self.b2 = FullLiePlusBackbone(config, skeleton, dct, velocity=True)
        self.b3 = FullLiePlusBackbone(config, skeleton, dct, velocity=True)
        self.gate_logits = nn.Parameter(torch.zeros(config['output_length'], 3))

    def forward(self, x_obs, horizon, observed_context=None):
        from lib.models.fd_simlpe import project_bone_lengths
        if not 1 <= horizon <= self.gate_logits.size(0):
            raise ValueError('TripleBranchLiePlus horizon must fit one prediction block')
        encoded = self.encoder(x_obs, observed_context)
        velocity = velocity_features(x_obs)
        third = velocity
        if self.third_branch_input == 'acceleration':
            third = acceleration_features(x_obs, smooth=self.acceleration_smoothing)
        geometry_out = self.b1(encoded, horizon)
        velocity_out = self.b2(dict(encoded, velocity_features=velocity), horizon)
        third_out = self.b3(dict(encoded, velocity_features=third), horizon)
        outputs = (geometry_out, velocity_out, third_out)
        means = torch.stack([out['xyz'] for out in outputs], dim=2)
        gate = self.gate_logits[:horizon].softmax(dim=-1)
        fused = (means * gate[None, :, :, None, None]).sum(2)
        context = encoded['context']
        return dict(xyz=project_bone_lengths(fused, self.skeleton, context['lengths']),
                    branch_hypotheses=tuple(out['xyz_hypotheses'] for out in outputs),
                    gate_weights=gate, aux=dict(gate_weights=gate), context=context)


def edge_adjacency(skeleton):
    a = torch.eye(len(skeleton.edges))
    for i, j in skeleton.pairs:
        a[i, j] = a[j, i] = 1
    return a / a.sum(-1, keepdim=True)


class MaskedGraph(GraphConvolution):
    """Positive, support-constrained learned adjacency; mask before normalization."""
    def __init__(self, channels, adjacency, identity=False):
        super().__init__(channels, channels, len(adjacency), adjacency, bias=False)
        self.register_buffer('support', (adjacency > 0).float())
        self.identity = identity
        nn.init.xavier_uniform_(self.W, gain=1e-3)

    def forward(self, x, mask):
        valid = mask[:, None, :, None].to(x.dtype)
        if self.identity:
            # Same trainable parameter count; off-diagonal parameters modulate
            # node-local gains, never exchange information across nodes.
            gain = self.A.sum(-1)
            return (x @ self.W) * gain[None, None, :, None] * valid
        a = self.A.abs() * self.support
        a = a[None] * mask[:, None, :]
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-8)
        return torch.einsum('bij,btjc->btic', a, (x * valid) @ self.W) * valid


class GroupedBackbone(nn.Module):
    def __init__(self, config, skeleton, dct):
        super().__init__()
        self.k = len(skeleton.edges)
        self.c = config.get('c_hidden', min(11, (config['hidden_dim']-1)//self.k))
        hidden = config['hidden_dim']
        global_dim = hidden - self.k * self.c
        if global_dim < 1:
            raise ValueError('Grouped hidden_dim must reserve positive global/root channels')
        self.grouped = config.get('grouped_projection', True) and config.get('frontend_gcn', True)
        self.every = max(0, config.get('gcn_every', 1))
        front = config.get('gcn_layers', 1) if config.get('frontend_gcn', True) else 0
        if not self.grouped and (front or self.every):
            raise ValueError('Graph branches require grouped_projection')
        c = config.get('c_per_edge', 12)
        self.edge_in = nn.Linear(6, c) if self.grouped else None
        adj = edge_adjacency(skeleton)
        identity = config.get('identity_adjacency', False)
        self.front = nn.ModuleList([MaskedGraph(c, adj, identity) for _ in range(front)])
        if self.grouped:
            self.edge_project = nn.Linear(c, self.c)
            self.root_project = nn.Linear(3*len(skeleton.roots), global_dim)
        else:
            self.motion_fc_in = nn.Linear(6*self.k+3*len(skeleton.roots), hidden)
        self.blocks = nn.ModuleList([MLPblock(hidden, config['input_length']) for _ in range(config['num_layers'])])
        self.mixers = nn.ModuleDict({str(i): MaskedGraph(self.c, adj, identity)
                                    for i in range(len(self.blocks)) if self.every and (i+1) % self.every == 0})
        self.motion_fc_out = nn.Linear(hidden, config.get('num_hypotheses', 4)*3*(self.k+len(skeleton.roots)))
        # Independent random rows break head symmetry, while retaining a small prior.
        nn.init.xavier_uniform_(self.motion_fc_out.weight, gain=1e-5)
        nn.init.zeros_(self.motion_fc_out.bias)
        self.register_buffer('dct', dct)

    def forward(self, encoded, horizon):
        if self.grouped:
            x = encoded['features']
            edge = torch.cat((x[..., :3*self.k].unflatten(-1, (self.k, 3)),
                              x[..., 3*self.k:6*self.k].unflatten(-1, (self.k, 3))), -1)
            valid = encoded['edge_valid'][:, None, :, None]
            edge = self.edge_in(edge) * valid
            for layer in self.front:
                edge = (edge + layer(edge, encoded['edge_valid'])) * valid
            edge = torch.matmul(self.dct, edge.flatten(2)).unflatten(-1, (self.k, edge.shape[-1]))
            edge = self.edge_project(edge) * valid
            roots = self.root_project(torch.matmul(self.dct, x[..., 6*self.k:]))
            x = torch.cat((edge.flatten(2), roots), -1)
        else:
            x = self.motion_fc_in(torch.matmul(self.dct, encoded['features']))
        x = x.transpose(1, 2)
        for i, block in enumerate(self.blocks):
            x = block(x)
            if self.grouped:
                edge = x[:, :self.k*self.c].transpose(1, 2).unflatten(-1, (self.k, self.c))
                edge = edge * encoded['edge_valid'][:, None, :, None]
                if str(i) in self.mixers:
                    edge = edge + self.mixers[str(i)](edge, encoded['edge_valid'])
                x = torch.cat((edge.flatten(2).transpose(1, 2), x[:, self.k*self.c:]), 1)
        return torch.matmul(self.dct.T, self.motion_fc_out(x.transpose(1, 2)))[:, :horizon]


def kinematic_rollout(u, omega, controls, dt, kinematic=True, tau=None, prior_lambda_min=0.0):
    if not 0 <= prior_lambda_min <= 1:
        raise ValueError('prior_lambda_min must be in [0,1]')
    states, velocities = [], []
    for t, inc in enumerate(controls.unbind(1), 1):
        prior = omega if tau is None else (prior_lambda_min + (1-prior_lambda_min)*torch.exp(-t * dt / tau)) * omega
        omega = tangent(prior + inc, u) if kinematic else inc
        u = (exp_so3(omega * dt if kinematic else inc) @ u[..., None]).squeeze(-1)
        states.append(u)
        velocities.append(omega)
    return torch.stack(states, 1), torch.stack(velocities, 1)


def predict(model, encoded, horizon):
    b = encoded['u'].shape[0]
    n = model.config.get('num_hypotheses', 4)
    out = model.backbone(encoded, horizon).reshape(b, horizon, n, -1).transpose(1, 2)
    controls = out[..., :3*model.k].reshape(b, n, horizon, model.k, 3)
    mask = encoded['edge_valid']
    ge, gr, beta = encoded.get('film', (None, None, None))
    if beta is not None:
        rms = controls.detach().square().mean((1,2,4), keepdim=True).sqrt()
    if ge is not None:
        controls = controls * (1+ge)
    if beta is not None:
        controls = controls + rms*beta
    controls = controls * mask[:, None, None, :, None]
    def repeat(x):
        return x[:, None].expand(-1, n, *x.shape[1:]).reshape(b*n, *x.shape[1:])
    u, omega = kinematic_rollout(repeat(encoded['u'][:, -1]), repeat(encoded['omega'][:, -1]),
                                controls.flatten(0, 1), model.dt, model.config.get('kinematic', True),
                                model.log_prior_tau.exp() if hasattr(model, 'log_prior_tau') else None,
                                model.config.get('prior_lambda_min', 0.0))
    root_delta = out[..., 3*model.k:].reshape(b*n, horizon, model.r, 3)
    if gr is not None:
        root_delta = (root_delta.reshape(b,n,horizon,model.r,3)*(1+gr)).flatten(0,1)
    roots = repeat(encoded['roots'][:, -1:]) + root_delta * repeat(encoded['context']['scale'])[:, None, None, None]
    xyz = model.skeleton.reconstruct(u, repeat(encoded['context']['lengths']), roots).reshape(b, n, horizon, 22, 3)
    aux = dict(u=u.reshape(b,n,horizon,model.k,3).mean(1), u_hypotheses=u.reshape(b,n,horizon,model.k,3),
               xyz_hypotheses=xyz, delta_omega_norm=controls.norm(dim=-1),
               omega_hypotheses=omega.reshape(b,n,horizon,model.k,3), controls_hypotheses=controls,
               controls_raw=controls.mean(1), edge_valid=mask,
               hypothesis_variance=xyz.var(1, unbiased=False).mean((2,3)))
    for key in ('history_reconstruction_error', 'invalid_edge_fraction', 'ambiguous_increment_fraction'):
        aux[key] = encoded[key]
    return dict(xyz=xyz.mean(1), xyz_hypotheses=xyz, aux=aux, context=encoded['context'])

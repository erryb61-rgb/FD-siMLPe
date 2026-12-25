"""Grouped edge backbone and multi-hypothesis Lie decoder. All units are SI."""
import torch
from torch import nn
from exps.baseline_h36m.mlp import MLPblock
from lib.gcn import GraphConvolution
from lib.geometry.so3 import exp_so3, tangent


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


def kinematic_rollout(u, omega, controls, dt, kinematic=True, tau=None):
    states, velocities = [], []
    for t, inc in enumerate(controls.unbind(1), 1):
        prior = omega if tau is None else torch.exp(-t * dt / tau) * omega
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
    controls = controls * mask[:, None, None, :, None]
    def repeat(x):
        return x[:, None].expand(-1, n, *x.shape[1:]).reshape(b*n, *x.shape[1:])
    u, omega = kinematic_rollout(repeat(encoded['u'][:, -1]), repeat(encoded['omega'][:, -1]),
                                controls.flatten(0, 1), model.dt, model.config.get('kinematic', True),
                                model.log_prior_tau.exp() if hasattr(model, 'log_prior_tau') else None)
    root_delta = out[..., 3*model.k:].reshape(b*n, horizon, model.r, 3)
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

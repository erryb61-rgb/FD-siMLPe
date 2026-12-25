import math
import torch
from torch import nn
from torch.nn import functional as F
from exps.baseline_h36m.mlp import TransMLP
from lib.geometry.skeleton import h36m_skeleton
from lib.geometry.motion_codec import GeometryMotionEncoder
from lib.geometry.so3 import exp_so3
from lib.models.fd_dynamics import integrate

MODES = ('baseline', 'geometry', 'lie', 'constant', 'free_control', 'damping', 'potential', 'full')


def dct_matrix(n):
    k = torch.arange(n, dtype=torch.float64)[:, None]
    i = torch.arange(n, dtype=torch.float64)[None, :]
    mat = math.sqrt(2/n)*torch.cos(math.pi*(i+.5)*k/n)
    mat[0] /= math.sqrt(2)
    return mat.float()


class ControlSiMLPe(nn.Module):
    def __init__(self, inp, hidden, out, frames, layers):
        super().__init__()
        self.motion_fc_in = nn.Linear(inp, hidden)
        self.motion_mlp = TransMLP(hidden, frames, True, False, layers, 'spatial')
        self.motion_fc_out = nn.Linear(hidden, out)
        nn.init.xavier_uniform_(self.motion_fc_out.weight, gain=1e-8)
        nn.init.zeros_(self.motion_fc_out.bias)
        self.register_buffer('dct', dct_matrix(frames))

    def forward(self, x, horizon):
        if x.shape[1] != self.dct.shape[0] or not 1 <= horizon <= x.shape[1]:
            raise ValueError('Fixed history length required, with 1 <= horizon <= history')
        x = torch.matmul(self.dct, x)
        x = self.motion_fc_in(x).transpose(1, 2)
        x = self.motion_mlp(x).transpose(1, 2)
        return torch.matmul(self.dct.T, self.motion_fc_out(x))[:, :horizon]


class HistoryDynamicsHead(nn.Module):
    def __init__(self, skeleton):
        super().__init__()
        self.skeleton = skeleton
        self.k, self.e = len(skeleton.edges), len(skeleton.pairs)
        self.net = nn.Sequential(nn.Linear(3*self.k+2*self.e, 32), nn.SiLU(), nn.Linear(32, self.k+2*self.e))
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        with torch.no_grad():
            self.net[-1].bias[:self.k+self.e].fill_(math.log(math.expm1(.1)))
            self.net[-1].bias[self.k+self.e:].zero_()

    def forward(self, encoded):
        u, omega, ctx = encoded['u'], encoded['omega'], encoded['context']
        mask = encoded['edge_valid']
        speed = omega.norm(dim=-1)
        omega_mask = encoded['omega_mask'] * mask[:, None]
        speed_avg = (speed*omega_mask).sum(1)/omega_mask.sum(1).clamp_min(1)
        left, right = zip(*self.skeleton.pairs)
        pair_valid = mask[:, left] & mask[:, right]
        cos = (u[:, :, left]*u[:, :, right]).sum(-1)
        features = torch.cat((speed_avg, speed[:, -1], ctx['lengths']/ctx['scale'][:, None]*mask,
                              cos.mean(1)*pair_valid, cos[:, -1]*pair_valid), -1)
        raw = self.net(features)
        d, k, c = torch.split(raw, (self.k, self.e, self.e), dim=-1)
        return F.softplus(d)*mask, F.softplus(k)*pair_valid, torch.tanh(c)*pair_valid


class FDSiMLPe(nn.Module):
    """Meters in/out. Ordinary FC/LN backbone: no full-network equivariance claim."""
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        if config.get('fixed_inertia', 1.) != 1.:
            raise ValueError('First implementation fixes inertia m=1')
        if config.get('geometry_mode', 'observable_forest') != 'observable_forest':
            raise ValueError('Only observable_forest is implemented')
        if config.get('backbone_mode', 'standard_simlpe') != 'standard_simlpe':
            raise ValueError('Only standard_simlpe backbone is implemented')
        self.mode = config['mode']
        if self.mode not in MODES:
            raise ValueError(self.mode)
        self.skeleton = h36m_skeleton()
        self.dt = 1/config['fps']
        self.encoder = GeometryMotionEncoder(self.skeleton, self.dt)
        self.k, self.r = len(self.skeleton.edges), len(self.skeleton.roots)
        if self.mode != 'constant':
            dim_in = 66 if self.mode == 'baseline' else 6*self.k+3*self.r
            dim_out = 66 if self.mode == 'baseline' else 3*self.k+3*self.r
            self.backbone = ControlSiMLPe(dim_in, config['hidden_dim'], dim_out,
                                         config['input_length'], config['num_layers'])
        if self.mode in ('free_control', 'damping', 'potential', 'full'):
            # Same parameter budget in all four dynamics ablations.
            self.dynamics_head = HistoryDynamicsHead(self.skeleton)

        if config.get('chain_control', False):
            # Preserve baseline RNG stream and initialization of existing layers.
            with torch.random.fork_rng(devices=[]):
                self.chain_head = nn.Sequential(nn.Linear(60, 32), nn.SiLU(), nn.Linear(32, 30))
                nn.init.zeros_(self.chain_head[-1].weight)
                nn.init.zeros_(self.chain_head[-1].bias)
            adjacency = torch.zeros(self.k, self.k)
            for i, j in self.skeleton.pairs:
                adjacency[i, j] = adjacency[j, i] = 1
            self.register_buffer('chain_adjacency', adjacency)

    def forward(self, x_obs, horizon=None, observed_context=None):
        horizon = self.config['output_length'] if horizon is None else horizon
        if x_obs.ndim != 4 or x_obs.shape[1:] != (self.config['input_length'], 22, 3):
            raise ValueError('Expected [B,50,22,3] XYZ meters')
        if not 1 <= horizon <= self.config['input_length']:
            raise ValueError('horizon outside supported range')
        if self.mode == 'baseline':
            xyz = self.backbone(x_obs.flatten(2), horizon).reshape(-1, horizon, 22, 3) + x_obs[:, -1:]
            return {'xyz': xyz, 'aux': {}, 'context': observed_context}
        encoded = self.encoder(x_obs, observed_context)
        b = x_obs.shape[0]
        if self.mode == 'constant':
            out = x_obs.new_zeros(b, horizon, 3*self.k+3*self.r)
        else:
            out = self.backbone(encoded['features'], horizon)
        controls = out[..., :3*self.k].reshape(b, horizon, self.k, 3)
        if hasattr(self, 'chain_head'):
            # Only observable neighboring edges; no extra joints or future labels.
            local = torch.cat((encoded['u'][:, -5:], encoded['omega'][:, -5:]*self.dt), -1)
            valid = encoded['edge_valid']
            local = local*valid[:, None, :, None]
            weights = self.chain_adjacency[None]*valid[:, None, :]
            weights = weights/weights.sum(-1, keepdim=True).clamp_min(1)
            neighbor = torch.einsum('bij,btjc->btic', weights, local)
            features = torch.cat((local, neighbor), -1).permute(0, 2, 1, 3).flatten(2)
            correction = self.chain_head(features).reshape(b, self.k, 10, 3).permute(0, 2, 1, 3)
            controls = controls + correction[:, :horizon]
        root_delta = out[..., 3*self.k:].reshape(b, horizon, self.r, 3)*encoded['context']['scale'][:, None, None, None]
        u0, w0 = encoded['u'][:, -1], encoded['omega'][:, -1]
        mask = encoded['edge_valid']
        controls = controls * mask[:, None, :, None]
        d = x_obs.new_zeros(b, self.k)
        k = x_obs.new_zeros(b, len(self.skeleton.pairs))
        c = torch.zeros_like(k)
        if hasattr(self, 'dynamics_head'):
            d, k, c = self.dynamics_head(encoded)
            if self.mode in ('free_control', 'potential'):
                d = d*0
            if self.mode in ('free_control', 'damping'):
                k = k*0
        if self.mode == 'geometry':
            u = F.normalize(u0[:, None]+controls, dim=-1, eps=1e-7)*mask[:, None, :, None]
            dynamics = {'u': u}
        elif self.mode == 'lie':
            # Direct angular increments (radians), not acceleration or angular velocity.
            states, state = [], u0
            for inc in controls.unbind(1):
                state = (exp_so3(inc) @ state[..., None]).squeeze(-1)
                states.append(state)
            u = torch.stack(states, 1)
            dynamics = {'u': u}
        else:
            dynamics = integrate(u0, w0, controls, d, k, c, self.skeleton.pairs,
                                 self.dt, self.config['substeps'], mask)
            u = dynamics['u']
        roots = encoded['roots'][:, -1:] + root_delta
        xyz = self.skeleton.reconstruct(u, encoded['context']['lengths'], roots)
        aux = dict(dynamics, controls_raw=controls, edge_valid=mask, damping=d, kappa=k, preferred_cos=c,
                   history_reconstruction_error=encoded['history_reconstruction_error'],
                   invalid_edge_fraction=encoded['invalid_edge_fraction'],
                   ambiguous_increment_fraction=encoded['ambiguous_increment_fraction'])
        return {'xyz': xyz, 'aux': aux, 'context': encoded['context']}


def rollout(model, history, horizon=25):
    """Re-encode predicted history per block, retaining ORIGINAL observed templates."""
    context, predictions, diagnostics = None, [], []
    left = horizon
    while left:
        step = min(left, model.config['output_length'])
        result = model(history, horizon=step, observed_context=context)
        context = result['context']
        predictions.append(result['xyz'])
        diagnostics.append(result['aux'])
        history = torch.cat((history[:, step:], result['xyz']), dim=1)
        left -= step
    return torch.cat(predictions, 1), diagnostics

import torch
from torch import nn
from torch.nn.functional import normalize
from lib.models.lie_plus import DualBranchLiePlus, velocity_features, acceleration_features
from lib.geometry.so3 import exp_so3, tangent


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Refiner(nn.Module):
    def __init__(self, width, nodes, dynamic, ctx):
        super().__init__()
        self.history = nn.Sequential(nn.Linear(width, ctx), nn.GELU(),
                                     nn.Linear(ctx, ctx), nn.GELU())
        self.mix = nn.Sequential(nn.Linear(ctx + 111, ctx), nn.GELU(),
                                 nn.Linear(ctx, ctx), nn.GELU())
        self.delta = zero(nn.Linear(ctx, nodes * 3))
        self.gate = zero(nn.Linear(ctx, 5 if dynamic else 1))
        nn.init.constant_(self.gate.bias, -2.)

    def forward(self, history, cond, groups):
        z = self.history(history.flatten(1))[:, None].expand(-1, cond.size(1), -1)
        z = self.mix(torch.cat((z, cond), -1))
        gate = self.gate(z).sigmoid()
        if gate.size(-1) == 5:
            gate = gate.index_select(-1, groups)
        return self.delta(z).unflatten(-1, (-1, 3)) * gate[..., None], gate.mean()


class Anchor(DualBranchLiePlus):
    def __init__(self, config, skeleton, dct):
        super().__init__(config, skeleton, dct)
        self.kind = k = config['anchor']
        self.enabled = True
        self.register_buffer('basis', dct.clone())
        self.low = config.get('k_low', 5)
        ctx = config.get('ctx', 64)
        e, r = len(skeleton.edges), len(skeleton.roots)
        assert (e, r) == (17, 5) and 1 <= self.low <= 50
        group = [3]*4 + [4]*4 + [0]*4 + [1]*5 + [2]*5
        self.register_buffer('rg', torch.tensor([group[i] for i in skeleton.roots]))
        self.register_buffer('eg', torch.tensor([group[j] for _, j in skeleton.edges]))
        if k in ('R1','R3','R4'):
            self.trend = Refiner(self.low*66, r, k == 'R4', ctx)
        if k in ('R2','R3','R4'):
            self.fine = Refiner(10*(3*e+66), e, k == 'R4', ctx)
        if k.startswith('C'):
            self.adapter = nn.Sequential(nn.Linear(204, ctx), nn.LayerNorm(ctx), nn.GELU())
            if k != 'C2':
                self.edge = zero(nn.Linear(ctx, e))
            if k != 'C1':
                self.root = zero(nn.Linear(ctx, r))
            if k == 'C4':
                self.acc = nn.Sequential(nn.Linear(50*66, ctx), nn.GELU(),
                                         zero(nn.Linear(ctx, 10*e*3)))

    def forward(self, x_obs, horizon, observed_context=None):
        if not self.enabled:
            return super().forward(x_obs, horizon, observed_context)
        assert 1 <= horizon <= 10
        if self.kind.startswith('C'):
            return super().forward(x_obs, horizon, observed_context, self.condition)
        out = super().forward(x_obs, horizon, observed_context)
        y, ctx = out['xyz'], out['context']
        sk = self.skeleton
        p, c = zip(*sk.edges)
        u = normalize(y[:,:,c] - y[:,:,p], dim=-1, eps=1e-7)
        roots = y[:,:,sk.roots]
        a, b = out['xyz_hypotheses'].detach().unbind(1)
        d = (a-b).norm(dim=-1)
        v = sum(h.detach().var(1, unbiased=False).sum(-1) for h in out['branch_hypotheses'])
        offset = ctx.get('anchor_offset', 0)
        t = (torch.arange(1, horizon+1, device=y.device, dtype=y.dtype)+offset)/25
        cond = torch.cat(((y.detach()-x_obs[:, -1:]).flatten(2), d, (v*.5).sqrt(),
                          t[None,:,None].expand(y.size(0),-1,-1)), -1)
        if hasattr(self, 'trend'):
            low = self.basis[:self.low] @ velocity_features(x_obs)
            dr, g = self.trend(low, cond, self.rg)
            roots = roots + dr
            out['aux']['trend_gate'] = g.detach()
            out['aux']['root_mm'] = dr.detach().norm(dim=-1).mean()*1000
        if hasattr(self, 'fine'):
            omega = self.encoder(x_obs, ctx)['omega'] / self.config['fps']
            hist = torch.cat((omega.flatten(2), acceleration_features(x_obs, True)), -1)
            da, g = self.fine(hist[:, -10:], cond, self.eg)
            da = tangent(da, u) * ctx['edge_valid'][:, None, :, None]
            u = (exp_so3(da) @ u[..., None]).squeeze(-1)
            out['aux']['fine_gate'] = g.detach()
            out['aux']['rotation_rad'] = da.detach().norm(dim=-1).mean()
        out['xyz'] = sk.reconstruct(u, ctx['lengths'], roots)
        out['anchor_penalty'] = (out['xyz']-y).norm(dim=-1).mean()
        out['aux']['correction_mm'] = out['anchor_penalty'].detach()*1000
        out['context'] = dict(ctx, anchor_offset=offset+horizon)
        return out

    def condition(self, feat, x, h):
        z = self.adapter(feat.detach())
        ge = .2*self.edge(z).tanh()[:,None,:,:,None] if hasattr(self,'edge') else None
        gr = .2*self.root(z).tanh()[:,None,:,:,None] if hasattr(self,'root') else None
        beta = None
        if hasattr(self, 'acc'):
            a = acceleration_features(x, True).flatten(1)
            beta = .1*self.acc(a).reshape(len(x),1,10,17,3)[:,:,:h].tanh()
        return ge, gr, beta

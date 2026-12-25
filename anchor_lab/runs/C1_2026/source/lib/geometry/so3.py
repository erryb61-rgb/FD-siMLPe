"""Column-vector active rotations. Ambiguous near-pi logs are masked, not guessed."""
import torch


def hat(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*v.shape[:-1], 3, 3)


def vee(m):
    return torch.stack((m[..., 2, 1], m[..., 0, 2], m[..., 1, 0]), -1)


def exp_so3(v):
    t2 = (v * v).sum(-1, keepdim=True)
    t = t2.clamp_min(1e-12).sqrt()
    a = torch.where(t2 < 1e-6, 1 - t2 / 6 + t2.square() / 120, torch.sin(t) / t)
    b = torch.where(t2 < 1e-6, .5 - t2 / 24 + t2.square() / 720, (1 - torch.cos(t)) / t.square())
    k = hat(v)
    eye = torch.eye(3, device=v.device, dtype=v.dtype)
    return eye + a.unsqueeze(-1) * k + b.unsqueeze(-1) * (k @ k)


def log_so3(r):
    """Return rotation vector and validity; near pi has no chosen axis branch."""
    s = vee((r - r.transpose(-1, -2)) * .5)
    sn = torch.linalg.vector_norm(s, dim=-1, keepdim=True)
    c = ((r.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) * .5).clamp(-1, 1)
    theta = torch.atan2(sn, c)
    valid = c.squeeze(-1) > -1 + 1e-5
    factor = torch.where(c > .9999, 1 + sn.square() / 6, theta / sn.clamp_min(1e-8))
    return torch.where(valid[..., None], s * factor, torch.zeros_like(s)), valid


def swing(a, b, eps=1e-7):
    """Minimum swing a->b; zero lengths / antipodes return zero and invalid mask."""
    na = torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    nb = torch.linalg.vector_norm(b, dim=-1, keepdim=True)
    a, b = a / na.clamp_min(eps), b / nb.clamp_min(eps)
    cross = torch.linalg.cross(a, b, dim=-1)
    sn = torch.linalg.vector_norm(cross, dim=-1, keepdim=True)
    c = (a * b).sum(-1, keepdim=True).clamp(-1, 1)
    valid = ((na > eps) & (nb > eps) & (c > -1 + 1e-5)).squeeze(-1)
    safe_c = torch.where(valid[..., None], c, torch.ones_like(c))
    theta = torch.atan2(sn, safe_c)
    factor = torch.where(safe_c > .9999, 1 + sn.square() / 6, theta / sn.clamp_min(eps))
    return torch.where(valid[..., None], cross * factor, torch.zeros_like(cross)), valid


def tangent(v, u):
    return v - (v * u).sum(-1, keepdim=True) * u

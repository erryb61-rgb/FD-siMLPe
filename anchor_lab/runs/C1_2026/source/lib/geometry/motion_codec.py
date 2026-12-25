import torch
from torch import nn
from lib.geometry.so3 import swing, tangent


class GeometryMotionEncoder(nn.Module):
    def __init__(self, skeleton, dt=.04):
        super().__init__()
        self.skeleton, self.dt = skeleton, dt

    def forward(self, x, observed_context=None):
        if x.ndim != 4 or x.shape[-2:] != (len(self.skeleton.joints), 3) or x.shape[1] < 2:
            raise ValueError('Expected [B,T,22,3] in meters with T>=2')
        parents, children = zip(*self.skeleton.edges)
        bones = x[:, :, children] - x[:, :, parents]
        norms = torch.linalg.vector_norm(bones, dim=-1)
        valid = norms > 1e-7
        u = bones / norms.clamp_min(1e-7)[..., None]
        inc, inc_valid = swing(u[:, :-1], u[:, 1:])
        inc_valid = inc_valid & valid[:, :-1] & valid[:, 1:]
        omega = torch.cat((torch.zeros_like(u[:, :1]), inc / self.dt), dim=1)
        omega_mask = torch.cat((torch.zeros_like(valid[:, :1]), inc_valid), dim=1)
        omega = omega * omega_mask[..., None]
        if observed_context is None:
            # CUDA median(dim) is rejected by deterministic algorithms; stable sort
            # gives the same lower-median convention without disabling determinism.
            lengths = norms.sort(dim=1, stable=True).values[:, (norms.shape[1]-1)//2]
            edge_valid = valid.all(dim=1)
            masked = torch.where(edge_valid, lengths, torch.full_like(lengths, float('inf')))
            count = edge_valid.sum(1)
            middle = ((count-1).clamp_min(0)//2)[:, None]
            scale = masked.sort(dim=1, stable=True).values.gather(1, middle).squeeze(1)
            scale = torch.where(count > 0, scale, torch.full_like(scale, .1)).clamp_min(1e-5)
            origin = x[:, -1, self.skeleton.roots[0]]
            context = {'lengths': lengths, 'edge_valid': edge_valid, 'scale': scale, 'origin': origin}
        else:
            context = observed_context
        edge_valid = context['edge_valid'] & valid.all(dim=1)
        roots = x[:, :, self.skeleton.roots]
        roots_norm = (roots - context['origin'][:, None, None]) / context['scale'][:, None, None, None]
        u = u * edge_valid[:, None, :, None]
        omega = tangent(omega, u) * edge_valid[:, None, :, None]
        features = torch.cat((u.flatten(2), (omega * self.dt).flatten(2), roots_norm.flatten(2)), -1)
        reconstructed = self.skeleton.reconstruct(u, context['lengths'], roots)
        return dict(u=u, omega=omega, omega_mask=omega_mask, edge_valid=edge_valid,
                    roots=roots, features=features, context=context,
                    history_reconstruction_error=(reconstructed-x).norm(dim=-1).mean(),
                    invalid_edge_fraction=(~edge_valid).float().mean(),
                    ambiguous_increment_fraction=(~inc_valid).float().mean())

import torch
from lib.geometry.so3 import exp_so3, tangent


def potential(u, kappa, preferred, pairs):
    if not pairs:
        return u.sum((-2, -1)) * 0, torch.zeros_like(u)
    left, right = zip(*pairs)
    s = (u[:, left] * u[:, right]).sum(-1) - preferred
    v = .5 * (kappa * s.square()).sum(-1)
    grad = torch.zeros_like(u)
    ix = torch.tensor(left, device=u.device)
    iy = torch.tensor(right, device=u.device)
    grad = grad.index_add(1, ix, (kappa*s)[..., None] * u[:, right])
    grad = grad.index_add(1, iy, (kappa*s)[..., None] * u[:, left])
    return v, grad


def integrate(u, omega, controls, damping, kappa, preferred, pairs, dt=.04, substeps=1, mask=None):
    if substeps not in (1, 2, 4):
        raise ValueError('substeps must be 1,2,4')
    h = dt / substeps
    if mask is None:
        mask = torch.ones_like(damping, dtype=torch.bool)
    damping = damping * mask
    if pairs:
        left, right = zip(*pairs)
        kappa = kappa * mask[:, left] * mask[:, right]
    u = u * mask[..., None]
    omega = tangent(omega, u) * mask[..., None]
    states, speeds, energies, residuals, unit_errors, horizontal_errors, powers, losses, projected, removed = ([] for _ in range(10))
    for raw in controls.unbind(1):
        for _ in range(substeps):
            v, grad = potential(u, kappa, preferred, pairs)
            e0 = .5*omega.square().sum((-2, -1)) + v
            tau = tangent(raw, u) * mask[..., None]
            power = (omega*tau).sum((-2, -1))
            dissipated = (damping * omega.square().sum(-1)).sum(-1)
            w = torch.exp(-damping[..., None]*h)*omega + h*(tau-torch.linalg.cross(u, grad, dim=-1))
            next_u = (exp_so3(h*w) @ u[..., None]).squeeze(-1)
            unit_errors.append(((next_u.norm(dim=-1)-1).abs()*mask).amax())
            horizontal_errors.append(((next_u*w).sum(-1).abs()*mask).amax())
            next_u = next_u / next_u.norm(dim=-1, keepdim=True).clamp_min(1e-7)
            omega = tangent(w, next_u) * mask[..., None]
            u = next_u
            v1, _ = potential(u, kappa, preferred, pairs)
            e1 = .5*omega.square().sum((-2, -1)) + v1
            residuals.append(e1-e0-h*(power-dissipated))
            powers.append(power)
            losses.append(dissipated)
            projected.append(tau.norm(dim=-1).mean(-1))
            removed.append(((raw-tau)*mask[..., None]).norm(dim=-1).mean(-1))
        states.append(u)
        speeds.append(omega)
        energies.append(e1)
    return dict(u=torch.stack(states, 1), omega=torch.stack(speeds, 1), energy=torch.stack(energies, 1),
                energy_residual=torch.stack(residuals, 1), active_power=torch.stack(powers, 1),
                damping_power=torch.stack(losses, 1), unit_error=torch.stack(unit_errors).amax(),
                horizontal_error=torch.stack(horizontal_errors).amax(),
                projected_control=torch.stack(projected, 1), removed_control=torch.stack(removed, 1))


def integrate_velocity_residual(u, omega0, residuals, dt=.04, mask=None):
    """Residual angular VELOCITY (rad/s), relative to fixed observed omega0.

    No acceleration recurrence, damping or potential. Retain unit directions
    and tangent angular velocities. This is a diagnostic kinematic variant.
    """
    if dt <= 0:
        raise ValueError('dt must be positive')
    if mask is None:
        mask = torch.ones_like(u[..., 0], dtype=torch.bool)
    u = u * mask[..., None]
    states, speeds = [], []
    for residual in residuals.unbind(1):
        omega = tangent(omega0 + residual, u) * mask[..., None]
        u = (exp_so3(dt * omega) @ u[..., None]).squeeze(-1)
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-7)
        u = u * mask[..., None]
        states.append(u)
        speeds.append(tangent(omega, u) * mask[..., None])
    return dict(u=torch.stack(states, 1), omega=torch.stack(speeds, 1))

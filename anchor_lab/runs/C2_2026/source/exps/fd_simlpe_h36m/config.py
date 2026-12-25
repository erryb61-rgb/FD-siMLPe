"""Paths resolved from this file, never from a substring of the folder name."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = dict(model_name='fd_simlpe', mode='full', input_length=50, output_length=10,
               grad_clip=float('inf'), warmup_steps=0, frontend_gcn=True,
               wta_mode='hard', wta_temperature=1.0, bone_reproject=False,
               prior_decay_mode='none', prior_decay_tau_init=1000.0,
               fps=25, num_layers=48, hidden_dim=66, substeps=1, fixed_inertia=1.0,
               geometry_mode='observable_forest', backbone_mode='standard_simlpe',
               velocity_loss_uses_dt=False, lambda_velocity=1.0,
               lambda_control=1e-6, lambda_control_smooth=1e-6, control_smooth_uses_dt=False,
               batch_size=32, accumulation_steps=8, num_workers=0, iterations=35000,
               learning_rate=3e-4, learning_rate_after=1e-5, lr_drop=30000,
               weight_decay=1e-4, seed=888, data_aug=True, save_every=5000,
               print_every=100, device='auto', data_root='data', output_dir='runs/fd_simlpe_h36m')


def resolve_path(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT/p


def device_name(name):
    import torch
    return ('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name

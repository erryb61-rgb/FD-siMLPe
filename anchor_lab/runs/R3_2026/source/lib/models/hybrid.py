"""HybridXYZ: dual Lie branches + a plain siMLPe XYZ branch, mixed by a learned per-frame gate."""
import torch
from torch import nn


class HybridXYZ(nn.Module):
    def __init__(self, config, skeleton, dct):
        super().__init__()
        from lib.models.fd_simlpe import ControlSiMLPe
        from lib.models.lie_plus import DualBranchLiePlus
        self.lie = DualBranchLiePlus(config, skeleton, dct)
        self.xyz = ControlSiMLPe(66, config.get('xyz_hidden', 66), 66,
                                 config['input_length'], config.get('xyz_layers', 48))
        # sigmoid(gate_raw[t]) = weight of the XYZ branch at frame t; init 0.5
        self.gate_raw = nn.Parameter(torch.zeros(config['output_length']))

    def forward(self, x_obs, horizon, observed_context=None):
        out = dict(self.lie(x_obs, horizon, observed_context))
        plain = self.xyz(x_obs.flatten(2), horizon).reshape(-1, horizon, 22, 3) + x_obs[:, -1:]
        g = torch.sigmoid(self.gate_raw[:horizon])[None, :, None, None]
        out.update(xyz_lie=out['xyz'], xyz_plain=plain, xyz=g*plain + (1-g)*out['xyz'])
        return out

import copy

import torch
import torch.nn.functional as F
from torch import nn
from mlp import build_mlps
from einops.layers.torch import Rearrange


class siMLPe(nn.Module):
    """原版 siMLPe：纯 MLP + spatial/temporal FC，无 GCN。"""

    def __init__(self, config):
        self.config = copy.deepcopy(config)
        super(siMLPe, self).__init__()
        self.arr0 = Rearrange('b n d -> b d n')
        self.arr1 = Rearrange('b d n -> b n d')

        self.motion_mlp = build_mlps(self.config.motion_mlp)
        self.temporal_fc_in = config.motion_fc_in.temporal_fc
        self.temporal_fc_out = config.motion_fc_out.temporal_fc

        if self.temporal_fc_in:
            self.motion_fc_in = nn.Linear(
                self.config.motion.pw3d_input_length_dct,
                self.config.motion.pw3d_input_length_dct)
        else:
            self.motion_fc_in = nn.Linear(self.config.motion.dim, self.config.motion.dim)

        if self.temporal_fc_out:
            self.motion_fc_out = nn.Linear(
                self.config.motion.pw3d_input_length_dct,
                self.config.motion.pw3d_input_length_dct)
        else:
            self.motion_fc_out = nn.Linear(self.config.motion.dim, self.config.motion.dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.motion_fc_out.weight, gain=1e-8)
        nn.init.constant_(self.motion_fc_out.bias, 0)

    def forward(self, motion_input):
        if self.temporal_fc_in:
            motion_feats = self.arr0(motion_input)
            motion_feats = self.motion_fc_in(motion_feats)
        else:
            motion_feats = self.motion_fc_in(motion_input)
            motion_feats = self.arr0(motion_feats)

        motion_feats = self.motion_mlp(motion_feats)

        if self.temporal_fc_out:
            motion_feats = self.motion_fc_out(motion_feats)
            motion_feats = self.arr1(motion_feats)
        else:
            motion_feats = self.arr1(motion_feats)
            motion_feats = self.motion_fc_out(motion_feats)

        return motion_feats


def _apply_dct(x, dct_m, deriv_input):
    if deriv_input:
        return torch.matmul(dct_m, x)
    return x


def _apply_idct(x, idct_m):
    return torch.matmul(idct_m, x)


def _decode_position(raw_dct, x_spatial, idct_m, out_len, deriv_output):
    pred = _apply_idct(raw_dct, idct_m)[:, :out_len]
    if deriv_output:
        pred = pred + x_spatial[:, -1:].repeat(1, out_len, 1)
    return pred


def _decode_velocity_series(raw_dct, idct_m, out_len):
    """未来速度序列 (B, L, C)，不做位置残差。"""
    return _apply_idct(raw_dct, idct_m)[:, :out_len]


class KinematicsMLP(nn.Module):
    """
    位置 / 速度 / 加速度 三分支 siMLPe。
    forward 输入空间域历史 (B, T, C)，输出融合后的未来位置 (B, L, C)。
    """

    def __init__(self, config):
        super().__init__()
        self.config = copy.deepcopy(config)
        self.out_len = int(config.motion.pw3d_target_length_train)
        self.deriv_input = bool(config.deriv_input)
        self.deriv_output = bool(config.deriv_output)

        self.pos_branch = siMLPe(copy.deepcopy(config))
        self.vel_branch = siMLPe(copy.deepcopy(config))
        self.acc_branch = siMLPe(copy.deepcopy(config))
        self.fusion_w = nn.Parameter(torch.ones(3))

    def _branch_position_from_velocity(self, vel_future, x_spatial):
        return x_spatial[:, -1:, :] + torch.cumsum(vel_future, dim=1)

    def _branch_position_from_acceleration(self, acc_future, x_spatial):
        v_spatial = x_spatial[:, 1:] - x_spatial[:, :-1]
        v0 = v_spatial[:, -1:, :]
        p0 = x_spatial[:, -1:, :]
        vel_future = v0 + torch.cumsum(acc_future, dim=1)
        return p0 + torch.cumsum(vel_future, dim=1)

    def forward(self, x_spatial, dct_m, idct_m):
        """
        x_spatial: (B, T, C) 空间域输入
        dct_m / idct_m: (1, T, T)
        """
        t = x_spatial.size(1)

        pos_in = _apply_dct(x_spatial, dct_m, self.deriv_input)
        pos_dct = self.pos_branch(pos_in)
        pos_fut = _decode_position(
            pos_dct, x_spatial, idct_m, self.out_len, self.deriv_output)

        v_raw = x_spatial[:, 1:] - x_spatial[:, :-1]
        v_pad = F.pad(v_raw, (0, 0, 0, 1), mode='replicate')
        vel_in = _apply_dct(v_pad, dct_m, self.deriv_input)
        vel_dct = self.vel_branch(vel_in)
        vel_fut = _decode_velocity_series(vel_dct, idct_m, self.out_len)
        pos_from_vel = self._branch_position_from_velocity(vel_fut, x_spatial)

        a_raw = v_raw[:, 1:] - v_raw[:, :-1]
        a_pad = F.pad(a_raw, (0, 0, 0, 2), mode='replicate')
        acc_in = _apply_dct(a_pad, dct_m, self.deriv_input)
        acc_dct = self.acc_branch(acc_in)
        acc_fut = _decode_velocity_series(acc_dct, idct_m, self.out_len)
        pos_from_acc = self._branch_position_from_acceleration(acc_fut, x_spatial)

        w = self.fusion_w
        fused = w[0] * pos_fut + w[1] * pos_from_vel + w[2] * pos_from_acc
        return fused

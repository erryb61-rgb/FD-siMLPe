"""冒烟测试：KinematicsMLP 前向 (B,50,69) -> (B,25,69)"""
import numpy as np
import torch

from config import config
from model import KinematicsMLP


def get_dct_matrix(N):
    dct_m = np.eye(N)
    for k in np.arange(N):
        for i in np.arange(N):
            w = np.sqrt(2 / N)
            if k == 0:
                w = np.sqrt(1 / N)
            dct_m[k, i] = w * np.cos(np.pi * (i + 1 / 2) * k / N)
    idct_m = np.linalg.inv(dct_m)
    return dct_m, idct_m


def main():
    config.use_kinematics = True
    config.motion.pw3d_target_length_train = 25
    dct_m, idct_m = get_dct_matrix(50)
    dct_m = torch.tensor(dct_m).float().cuda().unsqueeze(0)
    idct_m = torch.tensor(idct_m).float().cuda().unsqueeze(0)

    model = KinematicsMLP(config).cuda().eval()
    x = torch.randn(2, 50, 69, device='cuda')
    with torch.no_grad():
        y = model(x, dct_m, idct_m)
    assert y.shape == (2, 25, 69), y.shape
    print('OK shape', tuple(y.shape))


if __name__ == '__main__':
    main()

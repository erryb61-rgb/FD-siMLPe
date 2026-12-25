import os
import glob
import numpy as np
import pickle as pkl
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R

from utils.angle_to_joint import ang2joint

import torch
import torch.utils.data as data

class PW3DDataset(data.Dataset):
    def __init__(self, config, split_name, data_aug=True):
        super(PW3DDataset, self).__init__()
        self._split_name = split_name
        self._data_aug = data_aug
        self._root_dir = config.root_dir
        self._pw3d_anno_dir = config.pw3d_anno_dir

        self._pw3d_file_names = self._get_pw3d_names()
        self.pw3d_motion_input_length = config.motion.pw3d_input_length
        self.pw3d_motion_target_length = config.motion.pw3d_target_length

        self.motion_dim = config.motion.dim
        self._load_skeleton()
        self._all_pw3d_motion_poses = self._load_all()
        self._file_length = len(self._all_pw3d_motion_poses)

    def __len__(self):
        if self._file_length is not None:
            return self._file_length
        return len(self._all_pw3d_motion_poses)

    def _get_pw3d_names(self):
        assert self._split_name in ['train', 'test', 'validation']
        seq_names = glob.glob(os.path.join(self._pw3d_anno_dir, self._split_name, '*'))
        return seq_names

    def _load_skeleton(self):
        skeleton_info = np.load(
                os.path.join(self._root_dir, 'body_models', 'smpl_skeleton.npz')
                )
        # 3DPW poses_60Hz 为 24 个 SMPL 关节（论文称约 26、用 23）。
        # FK 使用 24 关节骨架，输出时去掉 root，得到 23 关节 (69 维)。
        self.p3d0 = torch.from_numpy(skeleton_info['p3d0']).float()[:, :24]
        parents = skeleton_info['parents']
        self.parent = {}
        for i in range(24):
            self.parent[i] = parents[i]

    def _preprocess(self, motion_feats):
        if motion_feats is None:
            return None
        seq_len = motion_feats.shape[0]

        if self.pw3d_motion_input_length + self.pw3d_motion_target_length < seq_len:
            start = np.random.randint(
                seq_len - self.pw3d_motion_input_length - self.pw3d_motion_target_length + 1)
            end = start + self.pw3d_motion_input_length
        else:
            return None

        motion_input = torch.zeros((self.pw3d_motion_input_length, motion_feats.shape[1]))
        motion_input[:end - start] = motion_feats[start:end]

        motion_target = torch.zeros((self.pw3d_motion_target_length, motion_feats.shape[1]))
        motion_target[:self.pw3d_motion_target_length] = motion_feats[end:end + self.pw3d_motion_target_length]

        motion = torch.cat([motion_input, motion_target], axis=0)
        return motion

    def _load_all(self):
        all_pw3d_motion_poses = []
        sample_rate = int(60 // 25)
        for pw3d_seq_name in tqdm(self._pw3d_file_names):
            pw3d_info = pkl.load(open(pw3d_seq_name, 'rb'), encoding='latin1')
            pw3d_motion_poses = pw3d_info['poses_60Hz']
            for i in range(len(pw3d_motion_poses)):
                N = len(pw3d_motion_poses[i])
                if N < (self.pw3d_motion_input_length + self.pw3d_motion_target_length) * sample_rate:
                    continue

                sampled_index = np.arange(0, N, sample_rate)
                motion_poses = pw3d_motion_poses[i][sampled_index]

                T = motion_poses.shape[0]
                # 24 SMPL joints -> FK -> drop root -> 23 joints (69-dim)
                motion_poses = motion_poses.reshape(T, 24, 3)
                motion_poses = R.from_rotvec(motion_poses.reshape(-1, 3)).as_rotvec()
                motion_poses = motion_poses.reshape(T, 24, 3)
                motion_poses[:, 0] = 0

                p3d0_tmp = self.p3d0.repeat([motion_poses.shape[0], 1, 1])
                motion_poses = ang2joint(
                    p3d0_tmp, torch.tensor(motion_poses).float(), self.parent
                ).reshape(-1, 24, 3)[:, 1:24].reshape(T, 69)

                all_pw3d_motion_poses.append(motion_poses)
        return all_pw3d_motion_poses

    def __getitem__(self, index):
        motion_poses = self._all_pw3d_motion_poses[index]
        motion = self._preprocess(motion_poses)
        if motion is None:
            while motion is None:
                index = np.random.randint(self._file_length)
                motion_poses = self._all_pw3d_motion_poses[index]
                motion = self._preprocess(motion_poses)

        if self._data_aug:
            if np.random.rand() > .5:
                idx = [i for i in range(motion.size(0) - 1, -1, -1)]
                idx = torch.LongTensor(idx)
                motion = motion[idx]

        motion_input = motion[:self.pw3d_motion_input_length].float()
        motion_target = motion[-self.pw3d_motion_target_length:].float()
        return motion_input, motion_target

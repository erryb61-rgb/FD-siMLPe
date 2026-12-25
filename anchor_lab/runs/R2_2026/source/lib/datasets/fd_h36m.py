"""H36M adapter: reuse original FK/preprocessing and fixed evaluation sampling."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from lib.datasets.h36m_eval import H36MEval
from lib.geometry.skeleton import JOINTS
from lib.utils.misc import find_indices_256

ACTIONS = ('walking', 'eating', 'smoking', 'discussion', 'directions', 'greeting', 'phoning',
           'posing', 'purchases', 'sitting', 'sittingdown', 'takingphoto', 'waiting', 'walkingdog', 'walkingtogether')
SPLITS = {'train': ('S1', 'S6', 'S7', 'S8', 'S9'), 'validation': ('S11',), 'test': ('S5',)}


def annotation_dir(data_root):
    root = Path(data_root)
    for candidate in (root/'h36m', root/'h3.6m', root):
        if all((candidate/s).is_dir() for s in ('S1', 'S5', 'S11')):
            return candidate.resolve()
    raise FileNotFoundError(f'H36M subjects not found under {root}')


class FDH36M(Dataset):
    _preprocess = H36MEval._preprocess

    def __init__(self, data_root, split, input_length=50, output_length=10, augment=False):
        if split not in SPLITS:
            raise ValueError(split)
        self.root = annotation_dir(data_root)
        self.input_length, self.output_length = input_length, output_length
        self.split, self.augment = split, augment and split == 'train'
        self.sequences, self.samples = [], []
        for subject in SPLITS[split]:
            for action_id, action in enumerate(ACTIONS):
                ids = []
                for sub in (1, 2):
                    path = self.root/subject/f'{action}_{sub}.txt'
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    # Original preprocessing already subsamples 50Hz -> 25Hz.
                    seq = self._preprocess(str(path)).float()/1000
                    if split == 'train':
                        seq = seq[:, JOINTS]
                    ids.append(len(self.sequences))
                    self.sequences.append(seq)
                if split == 'train':
                    for seq_id in ids:
                        self.samples.extend((seq_id, start, action_id) for start in
                                            range(len(self.sequences[seq_id])-input_length-output_length+1))
                else:
                    windows = find_indices_256(*(len(self.sequences[i]) for i in ids),
                                               input_length+output_length, input_n=input_length)
                    for seq_id, selected in zip(ids, windows):
                        self.samples.extend((seq_id, int(row[0]), action_id) for row in selected)
        if not self.samples:
            raise ValueError('No valid windows')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        seq_id, start, action = self.samples[index]
        motion = self.sequences[seq_id][start:start+self.input_length+self.output_length]
        if self.augment and torch.rand(()) > .5:
            motion = motion.flip(0)
        return motion[:self.input_length], motion[self.input_length:], action


class ReplayBatchSampler(Sampler):
    """Infinite shuffled epochs, drop_last, exact cursor checkpoint with workers=0."""
    def __init__(self, size, batch_size, seed):
        self.size, self.batch_size = size, batch_size
        if size < batch_size:
            raise ValueError('Dataset smaller than a batch')
        self.generator = torch.Generator().manual_seed(seed)
        self.permutation, self.cursor = [], 0

    def __iter__(self):
        while True:
            if self.cursor+self.batch_size > len(self.permutation):
                self.permutation = torch.randperm(self.size, generator=self.generator).tolist()
                self.cursor = 0
            end = self.cursor+self.batch_size
            batch = self.permutation[self.cursor:end]
            self.cursor = end
            yield batch

    def __len__(self):
        return self.size//self.batch_size

    def state_dict(self):
        return dict(permutation=self.permutation, cursor=self.cursor, generator=self.generator.get_state())

    def load_state_dict(self, state):
        self.permutation, self.cursor = state['permutation'], state['cursor']
        self.generator.set_state(state['generator'])

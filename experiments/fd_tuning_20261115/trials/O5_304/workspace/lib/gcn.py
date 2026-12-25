import os
import numpy as np
import torch
from torch import nn


# SMPL / SMPL-H 24 关节 parent（0-indexed）。52 关节骨架的前 24 个与此一致。
SMPL24_PARENT = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
]


def load_smpl_parents(root_dir, n_joints=52):
    path = os.path.join(root_dir, 'body_models', 'smpl_skeleton.npz')
    if os.path.isfile(path):
        parents = np.load(path)['parents'].astype(np.int64).tolist()
        return parents[:n_joints]
    return (SMPL24_PARENT + [-1] * max(0, n_joints - 24))[:n_joints]


def build_adj_from_parents(parents, used, node_n=None):
    """骨架边 + 自环，行归一化。used 为原始骨架中保留的关节下标。"""
    used = list(used)
    node_n = node_n or len(used)
    orig_to_used = {j: i for i, j in enumerate(used)}
    A = torch.zeros(node_n, node_n)

    def nearest_used_parent(j):
        p = int(parents[j]) if j < len(parents) else -1
        seen = set()
        while p >= 0 and p not in seen:
            seen.add(p)
            if p in orig_to_used:
                return p
            p = int(parents[p]) if p < len(parents) else -1
        return -1

    for j in used:
        i = orig_to_used[j]
        p = nearest_used_parent(j)
        if p != -1:
            pi = orig_to_used[p]
            A[i, pi] = 1.0
            A[pi, i] = 1.0

    A = A + torch.eye(node_n)
    deg = A.sum(dim=1, keepdim=True).clamp(min=1.0)
    return A / deg


def amass25_used():
    # lib/datasets/amass.py: [:, 4:29] → 25 关节
    return list(range(4, 29))


def pw3d23_used():
    # lib/datasets/pw3d.py: 24 SMPL 去掉 root → 23 关节
    return list(range(1, 24))


class GraphConvolution(nn.Module):
    """support = X @ W, output = A @ support + b。A 为可学习邻接矩阵。"""

    def __init__(self, in_features, out_features, node_n, adj=None, bias=True, renorm=False):
        super().__init__()
        self.renorm = renorm
        self.W = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.b = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('b', None)
        if adj is None:
            adj = torch.eye(node_n)
        self.A = nn.Parameter(adj.clone().float())
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W)
        if self.b is not None:
            nn.init.zeros_(self.b)

    def forward(self, x):
        support = torch.matmul(x, self.W)
        A = self.A
        if self.renorm:
            # 前向时行归一化，保持 A 为合法图传播矩阵（不增加参数）
            A = A / A.sum(dim=1, keepdim=True).clamp(min=1e-6)
        output = torch.matmul(A.unsqueeze(0), support)
        if self.b is not None:
            output = output + self.b
        return output


class SpatialGCN(nn.Module):
    """(B, T, node_n*3) → (B*T, node_n, 3) 图卷积 → 还原。默认单层 3→3，参数远小于 Linear(D,D)。"""

    def __init__(self, node_n, adj, in_c=3, hidden_c=3, out_c=3, dropout=0.0, tiny_init=False, renorm=False):
        super().__init__()
        self.node_n = node_n
        self.in_c = in_c
        self.out_c = out_c
        if hidden_c is None or hidden_c == in_c == out_c:
            self.gcn1 = GraphConvolution(in_c, out_c, node_n, adj=adj, renorm=renorm)
            self.gcn2 = None
        else:
            self.gcn1 = GraphConvolution(in_c, hidden_c, node_n, adj=adj, renorm=renorm)
            self.gcn2 = GraphConvolution(hidden_c, out_c, node_n, adj=adj, renorm=renorm)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        if tiny_init:
            self._tiny_init()

    def _tiny_init(self):
        last = self.gcn2 if self.gcn2 is not None else self.gcn1
        nn.init.xavier_uniform_(last.W, gain=1e-8)
        if last.b is not None:
            nn.init.zeros_(last.b)

    def forward(self, x):
        b, t, d = x.shape
        xj = x.view(b * t, self.node_n, self.in_c)
        y = self.gcn1(xj)
        if self.gcn2 is not None:
            y = self.act(y)
            y = self.dropout(y)
            y = self.gcn2(y)
        y = self.dropout(y)
        return y.view(b, t, self.node_n * self.out_c)

"""Observable H36M forest, derived from the repository's actual FK offsets."""
from dataclasses import dataclass
import numpy as np
import torch
from lib.utils.misc import _some_variables

JOINTS = (2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 21, 22, 25, 26, 27, 29, 30)


@dataclass(frozen=True)
class Skeleton:
    joints: tuple
    edges: tuple
    roots: tuple
    pairs: tuple
    aliases: tuple

    def reconstruct(self, u, lengths, roots):
        points = {j: roots[..., i, :] for i, j in enumerate(self.roots)}
        for i, (parent, child) in enumerate(self.edges):
            points[child] = points[parent] + lengths[:, None, i, None] * u[..., i, :]
        return torch.stack([points[j] for j in range(len(self.joints))], dim=-2)


def h36m_skeleton():
    parents, offsets, _, _ = _some_variables()
    index = {j: i for i, j in enumerate(JOINTS)}
    edges, roots, aliases = [], [], []
    for child in JOINTS:
        p = int(parents[child])
        # A zero native offset proves coordinate equality with its parent in FK.
        # Never cross a missing node with a nonzero offset.
        while p not in index and p >= 0 and np.linalg.norm(offsets[p]) < 1e-10:
            aliases.append((p, int(parents[p])))
            p = int(parents[p])
        if p in index:
            edges.append((index[p], index[child]))
        else:
            roots.append(index[child])
    # Topological order, independent of input-index order.
    pending, ordered, known = edges[:], [], set(roots)
    while pending:
        ready = [e for e in pending if e[0] in known]
        if not ready:
            raise ValueError('Cyclic or incomplete observable skeleton')
        for e in ready:
            ordered.append(e)
            known.add(e[1])
            pending.remove(e)
    pairs = tuple((i, j) for i, e in enumerate(ordered) for j, f in enumerate(ordered)
                  if i < j and set(e).intersection(f))
    return Skeleton(JOINTS, tuple(ordered), tuple(roots), pairs, tuple(sorted(set(aliases))))

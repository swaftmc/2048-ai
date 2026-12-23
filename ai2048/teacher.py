"""The trained n-tuple network (ntuple/ntuple.cpp) as a batched torch teacher.

Same features, same order, same weights file as the C++: V = sum of 4 six-cell lookup tables read
under all 8 board symmetries, in raw score points.
"""
from __future__ import annotations

import numpy as np
import torch

PATTERNS = ((0, 1, 2, 3, 4, 5), (4, 5, 6, 7, 8, 9), (0, 1, 2, 4, 5, 6), (4, 5, 6, 8, 9, 10))
TABLE = 16**6
N_WEIGHTS = len(PATTERNS) * TABLE


def _feature_cells() -> list[list[int]]:
    feats = []
    for pat in PATTERNS:
        for flip in (False, True):
            g = [[r * 4 + (3 - c if flip else c) for c in range(4)] for r in range(4)]
            for _ in range(4):
                flat = [v for row in g for v in row]
                feats.append([flat[i] for i in pat])
                g = [[g[c][3 - r] for c in range(4)] for r in range(4)]
    return feats


class NTupleTeacher:
    def __init__(self, weights: np.ndarray, device="cpu"):
        assert weights.size == N_WEIGHTS, "not an n-tuple weight array"
        self.w = torch.from_numpy(np.ascontiguousarray(weights, dtype=np.float32)).to(device)
        self.cells = torch.tensor(_feature_cells(), device=device)  # (32,6)
        self.shift = torch.tensor([0, 4, 8, 12, 16, 20], device=device)
        self.offset = torch.arange(4, device=device).repeat_interleave(8) * TABLE  # (32,)

    @classmethod
    def load(cls, path: str, device="cpu"):
        """Read a weights.bin checkpoint (the learning-rate state after the weights is ignored)."""
        return cls(np.fromfile(path, dtype="<f4", count=N_WEIGHTS), device)

    def value(self, boards: torch.Tensor) -> torch.Tensor:
        """(B,16) exponents -> (B,) expected future score."""
        t = boards.long()[:, self.cells]  # (B,32,6)
        idx = (t << self.shift).sum(-1) + self.offset
        return self.w[idx].sum(-1)

    def q(self, after: torch.Tensor, reward: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """reward + V for (N,4,16) afterstates, in points; illegal moves are -1e9."""
        v = self.value(after.reshape(-1, 16)).view(after.shape[0], 4)
        return (reward + v).masked_fill(~legal, -1e9)

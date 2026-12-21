"""Batched 2048 on torch tensors (CPU or GPU).

Board: ``(N, 16)`` integer tensor, row-major, each cell holds the *exponent* of its tile
(0 = empty, 1 = 2, 2 = 4, ... 11 = 2048, max 15 = 32768; a merge past 15 saturates).
Moves: 0 = left, 1 = right, 2 = up, 3 = down.

Moves are table lookups. A row of four exponents packs into a 16-bit code; a table of
65,536 entries gives the row after sliding left and the score it earned. Right is the same
table on the reversed row, up/down are left/right on columns. So one move for N boards is a
handful of gathers - thousands of games advance per kernel launch.

Terminology: the *afterstate* is the board right after your move, before the random tile
spawns. It is deterministic given (board, move), which is why the value network is trained on
afterstates: no randomness has to be averaged out of the input.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

LEFT, RIGHT, UP, DOWN = 0, 1, 2, 3
DIR_NAMES = ("left", "right", "up", "down")
N_CELLS = 16
MAX_EXP = 15
P_FOUR = 0.1  # a spawned tile is a 4 with this probability, otherwise a 2


# --------------------------------------------------------------------------- tables
def _build_left_tables() -> tuple[np.ndarray, np.ndarray]:
    """Slide-left result and score for every possible 4-cell row."""
    codes = np.arange(1 << 16)
    e = np.stack([(codes >> (4 * i)) & 15 for i in range(4)], axis=1)
    order = np.argsort(e == 0, axis=1, kind="stable")  # non-empty tiles first, order kept
    x = np.take_along_axis(e, order, axis=1)
    x0, x1, x2, x3 = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    # Scan left to right; a tile that just merged cannot merge again, so [4,4,4,4] -> [8,8].
    m01 = (x0 == x1) & (x0 != 0)
    m12 = (x1 == x2) & (x1 != 0) & ~m01
    m23 = (x2 == x3) & (x2 != 0) & ~m12
    up = lambda v: np.minimum(v + 1, MAX_EXP)  # noqa: E731
    o0 = np.where(m01, up(x0), x0)
    o1 = np.where(m01, np.where(m23, up(x2), x2), np.where(m12, up(x1), x1))
    o2 = np.where(m01, np.where(m23, 0, x3), np.where(m12, x3, np.where(m23, up(x2), x2)))
    o3 = np.where(m01 | m12 | m23, 0, x3)
    out = o0 | (o1 << 4) | (o2 << 8) | (o3 << 12)
    reward = (
        m01 * (1 << (x0 + 1)) + m12 * (1 << (x1 + 1)) + m23 * (1 << (x2 + 1))
    ).astype(np.float32)
    return out.astype(np.int64), reward


def _reverse_codes() -> np.ndarray:
    c = np.arange(1 << 16)
    return ((c & 15) << 12) | (((c >> 4) & 15) << 8) | (((c >> 8) & 15) << 4) | (c >> 12)


@lru_cache(maxsize=1)
def _numpy_tables():
    left, left_rew = _build_left_tables()
    rev = _reverse_codes()
    right = rev[left[rev]]
    right_rew = left_rew[rev]
    codes = np.arange(1 << 16)
    unpack = np.stack([(codes >> (4 * i)) & 15 for i in range(4)], axis=1)
    return left, left_rew, right, right_rew, unpack


class Game:
    """Rules engine bound to a device. Cheap to build; tables are cached per device."""

    def __init__(self, device: str | torch.device = "cpu", seed: int | None = None):
        self.device = torch.device(device)
        left, left_rew, right, right_rew, unpack = _numpy_tables()
        d = self.device
        self.next_row = (torch.from_numpy(left).to(d), torch.from_numpy(right).to(d))
        self.row_reward = (torch.from_numpy(left_rew).to(d), torch.from_numpy(right_rew).to(d))
        self.unpack = torch.from_numpy(unpack).to(d)
        self.shifts = torch.tensor([0, 4, 8, 12], device=d)
        self.gen = torch.Generator(device=d)
        self.gen.manual_seed(seed if seed is not None else torch.seed() % (2**63))

    # ---- moves
    def afterstates(self, boards: torch.Tensor):
        """All four moves at once.

        Returns ``after (N,4,16)`` (the board after sliding, before the spawn),
        ``reward (N,4)`` (score from merges, float32) and ``legal (N,4)`` (bool).
        """
        b = boards.long()
        n = b.shape[0]
        g = b.view(n, 4, 4)
        row_codes = (g << self.shifts).sum(-1)  # (N,4): code of each row, cell 0 = low nibble
        col_codes = (g.transpose(1, 2) << self.shifts).sum(-1)  # code of each column, top first
        afters, rewards = [], []
        for d, codes in ((LEFT, row_codes), (RIGHT, row_codes), (UP, col_codes), (DOWN, col_codes)):
            side = d & 1  # 0 -> use the left table, 1 -> the right table
            new = self.unpack[self.next_row[side][codes]]  # (N,4,4)
            if d >= UP:
                new = new.transpose(1, 2)
            afters.append(new.reshape(n, 16))
            rewards.append(self.row_reward[side][codes].sum(-1))
        after = torch.stack(afters, 1)
        reward = torch.stack(rewards, 1)
        legal = (after != b[:, None, :]).any(-1)
        return after.to(boards.dtype), reward, legal

    def spawn(self, boards: torch.Tensor) -> torch.Tensor:
        """Drop one tile (90% a 2, 10% a 4) on a random empty cell of every board.

        Boards with no empty cell are returned unchanged."""
        n = boards.shape[0]
        empty = boards == 0
        has = empty.any(1)
        w = empty.float()
        w[~has] = 1.0  # multinomial needs a non-zero row; the result is discarded below
        idx = torch.multinomial(w, 1, generator=self.gen)
        val = 1 + (torch.rand(n, 1, device=self.device, generator=self.gen) < P_FOUR).long()
        out = boards.scatter(1, idx, val.to(boards.dtype))
        return torch.where(has[:, None], out, boards)

    def new_boards(self, n: int, dtype=torch.uint8) -> torch.Tensor:
        b = torch.zeros(n, N_CELLS, dtype=dtype, device=self.device)
        return self.spawn(self.spawn(b))

    def step(self, boards: torch.Tensor, actions: torch.Tensor):
        """Play ``actions`` (N,) on ``boards``. Illegal moves leave the board unchanged.

        Returns ``(next_boards, reward, moved)`` where next_boards includes the new tile."""
        after, reward, legal = self.afterstates(boards)
        ar = torch.arange(boards.shape[0], device=self.device)
        moved = legal[ar, actions]
        chosen = after[ar, actions]
        nxt = torch.where(moved[:, None], self.spawn(chosen), boards)
        return nxt, torch.where(moved, reward[ar, actions], torch.zeros_like(reward[:, 0])), moved


def is_dead(legal: torch.Tensor) -> torch.Tensor:
    return ~legal.any(1)


def max_tile(boards: torch.Tensor) -> torch.Tensor:
    """Largest tile value (not exponent) per board."""
    return 1 << boards.long().max(1).values


# --------------------------------------------------------------------------- symmetry
@lru_cache(maxsize=1)
def _sym_perms() -> np.ndarray:
    """The 8 symmetries of the square as index permutations: sym_board = board[perm]."""
    idx = np.arange(16).reshape(4, 4)
    perms = []
    for flip in (False, True):
        m = idx[:, ::-1] if flip else idx
        for k in range(4):
            perms.append(np.rot90(m, k).reshape(16))
    return np.stack(perms)


def sym_perms(device="cpu") -> torch.Tensor:
    return torch.from_numpy(_sym_perms()).to(device)


def apply_sym(boards: torch.Tensor, sym_ids: torch.Tensor, perms: torch.Tensor) -> torch.Tensor:
    """Transform each board by its own symmetry id (0..7)."""
    return boards.gather(1, perms[sym_ids])


# --------------------------------------------------------------------------- reference
def reference_move(board: list[int], d: int) -> tuple[list[int], int]:
    """Slow, obviously-correct single-board move on exponent lists. Used by the tests."""

    def slide(line: list[int]) -> tuple[list[int], int]:
        tiles = [v for v in line if v]
        out, score, i = [], 0, 0
        while i < len(tiles):
            if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
                out.append(min(tiles[i] + 1, MAX_EXP))
                score += 1 << (tiles[i] + 1)
                i += 2
            else:
                out.append(tiles[i])
                i += 1
        return out + [0] * (4 - len(out)), score

    g = [board[r * 4:(r + 1) * 4] for r in range(4)]
    total = 0
    if d in (LEFT, RIGHT):
        for r in range(4):
            line = g[r][::-1] if d == RIGHT else g[r]
            new, s = slide(line)
            g[r] = new[::-1] if d == RIGHT else new
            total += s
    else:
        for c in range(4):
            col = [g[r][c] for r in range(4)]
            col = col[::-1] if d == DOWN else col
            new, s = slide(col)
            new = new[::-1] if d == DOWN else new
            for r in range(4):
                g[r][c] = new[r]
            total += s
    return [v for row in g for v in row], total

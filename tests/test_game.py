import random

import pytest
import torch

from ai2048.game import (DOWN, LEFT, RIGHT, UP, Game, apply_sym, is_dead, max_tile,
                         reference_move, sym_perms)


def random_boards(n, seed=0, fill=0.6):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        out.append([rnd.choice([1, 1, 2, 3, 4, 5, 8, 11]) if rnd.random() < fill else 0 for _ in range(16)])
    return out


def test_known_rows():
    g = Game(seed=0)
    cases = {  # row in exponents -> expected left-slide + score
        (1, 1, 1, 1): ((2, 2, 0, 0), 8),
        (1, 1, 1, 0): ((2, 1, 0, 0), 4),
        (2, 3, 3, 4): ((2, 4, 4, 0), 16),
        (0, 1, 0, 1): ((2, 0, 0, 0), 4),
        (1, 2, 3, 4): ((1, 2, 3, 4), 0),
        (3, 3, 4, 4): ((4, 5, 0, 0), 48),
    }
    for row, (want, score) in cases.items():
        b = torch.tensor([list(row) + [0] * 12])
        after, reward, _ = g.afterstates(b)
        assert tuple(after[0, LEFT, :4].tolist()) == want, row
        assert reward[0, LEFT].item() == score, row


def test_matches_reference_on_random_boards():
    g = Game(seed=0)
    boards = random_boards(3000)
    after, reward, legal = g.afterstates(torch.tensor(boards))
    for i, b in enumerate(boards):
        for d in range(4):
            want, score = reference_move(b, d)
            assert after[i, d].tolist() == want, (b, d)
            assert reward[i, d].item() == score, (b, d)
            assert bool(legal[i, d]) == (want != b)


def test_directions_are_what_they_say():
    g = Game(seed=0)
    b = torch.zeros(1, 16, dtype=torch.long)
    b[0, 5] = 3  # row 1, col 1
    after, _, _ = g.afterstates(b)
    where = {d: after[0, d].nonzero().item() for d in range(4)}
    assert where == {LEFT: 4, RIGHT: 7, UP: 1, DOWN: 13}


def test_dead_board():
    g = Game(seed=0)
    checker = [1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1]
    _, _, legal = g.afterstates(torch.tensor([checker]))
    assert is_dead(legal).item()
    checker[15] = 2  # now two equal neighbours -> a merge exists
    _, _, legal = g.afterstates(torch.tensor([checker]))
    assert not is_dead(legal).item()


def test_spawn_distribution_and_placement():
    g = Game(seed=1)
    b = torch.zeros(20000, 16, dtype=torch.uint8)
    b[:, :8] = 5  # half the board is full
    s = g.spawn(b)
    new = s - b
    assert ((new > 0).sum(1) == 1).all()  # exactly one new tile
    assert (s[:, :8] == 5).all()  # only on empty cells
    vals = new.sum(1)
    assert set(vals.unique().tolist()) == {1, 2}
    assert 0.08 < (vals == 2).float().mean().item() < 0.12


def test_spawn_on_full_board_is_noop():
    g = Game(seed=0)
    b = torch.full((3, 16), 4, dtype=torch.uint8)
    assert torch.equal(g.spawn(b), b)


def test_step_illegal_move_changes_nothing():
    g = Game(seed=0)
    b = torch.zeros(1, 16, dtype=torch.uint8)
    b[0, 0] = 2
    nxt, r, moved = g.step(b, torch.tensor([LEFT]))  # already against the left wall
    assert not moved.item() and torch.equal(nxt, b) and r.item() == 0


def test_random_play_conserves_tile_mass():
    g = Game(seed=3)
    b = g.new_boards(256).long()
    gen = torch.Generator().manual_seed(0)
    spawned = (2.0 ** b).sum(1) - 2 ** (b == 0).sum(1)  # sum of tile values
    for _ in range(60):
        before = (torch.where(b > 0, 2 ** b, 0)).sum(1)
        a = torch.randint(0, 4, (256,), generator=gen)
        nxt, _, moved = g.step(b, a)
        gain = (torch.where(nxt > 0, 2 ** nxt.long(), 0)).sum(1) - before
        assert set(gain[moved].tolist()) <= {2, 4}  # merging never creates or destroys mass
        assert (gain[~moved] == 0).all()
        b = nxt.long()


def test_symmetries_commute_with_moves():
    g = Game(seed=0)
    perms = sym_perms()
    boards = torch.tensor(random_boards(200, seed=5))
    after, reward, _ = g.afterstates(boards)
    for s in range(8):
        sid = torch.full((200,), s)
        tb = apply_sym(boards, sid, perms)
        tafter, treward, _ = g.afterstates(tb)
        for i in range(200):
            base = sorted((apply_sym(after[i, d][None], sid[:1], perms)[0].tolist(), reward[i, d].item()) for d in range(4))
            got = sorted((tafter[i, d].tolist(), treward[i, d].item()) for d in range(4))
            assert base == got


def test_max_tile():
    assert max_tile(torch.tensor([[0] * 15 + [11]])).item() == 2048

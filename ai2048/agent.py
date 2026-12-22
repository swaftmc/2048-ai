"""Acting with a value network: greedy 1-ply over afterstates, optional symmetry averaging."""
from __future__ import annotations

import time

import torch

from ai2048.game import Game, apply_sym, sym_perms

NEG = -1.0e9


@torch.no_grad()
def afterstate_values(net, after: torch.Tensor, tta: bool = False, amp: bool = False) -> torch.Tensor:
    """V for a (N,4,16) stack of afterstates -> (N,4).

    tta=True averages the net over the 8 board symmetries (2048 is symmetric, the net only
    approximately so) - slower by 8x, noticeably steadier."""
    n = after.shape[0]
    flat = after.reshape(n * 4, 16)
    with torch.autocast(device_type=flat.device.type, enabled=amp):
        if not tta:
            return net(flat).float().view(n, 4)
        perms = sym_perms(flat.device)
        total = 0.0
        for s in range(8):
            total = total + net(flat[:, perms[s]]).float()
        return (total / 8).view(n, 4)


@torch.no_grad()
def q_values(net, game: Game, boards, reward_scale: float, tta=False, amp=False, gamma: float = 1.0):
    """reward/scale + V(afterstate) for every move; illegal moves get -1e9."""
    after, reward, legal = game.afterstates(boards)
    q = reward / reward_scale + gamma * afterstate_values(net, after, tta, amp)
    return q.masked_fill(~legal, NEG), legal, after, reward


@torch.no_grad()
def play_games(net, game: Game, n_games: int, reward_scale: float, tta=False, amp=False,
               max_steps: int = 200_000, gamma: float = 1.0):
    """Play n_games greedy games to the end. Returns (scores, max_exponents, move_counts)."""
    boards = game.new_boards(n_games)
    alive = torch.ones(n_games, dtype=torch.bool, device=game.device)
    score = torch.zeros(n_games, device=game.device, dtype=torch.float64)
    moves = torch.zeros(n_games, device=game.device, dtype=torch.long)
    for _ in range(max_steps):
        q, legal, after, reward = q_values(net, game, boards, reward_scale, tta, amp, gamma)
        alive &= legal.any(1)
        if not alive.any():
            break
        a = q.argmax(1)
        ar = torch.arange(n_games, device=game.device)
        chosen = after[ar, a]
        nxt = game.spawn(chosen)
        boards = torch.where(alive[:, None], nxt, boards)
        score += torch.where(alive, reward[ar, a], torch.zeros_like(reward[:, 0])).double()
        moves += alive.long()
    return score.cpu(), boards.long().max(1).values.cpu(), moves.cpu()


def summarize(scores, max_exp, moves) -> dict:
    tiles = {}
    for t in (11, 12, 13, 14):  # 2048 .. 16384
        tiles[str(1 << t)] = float((max_exp >= t).float().mean())
    tiles["1024"] = float((max_exp >= 10).float().mean())
    tiles["512"] = float((max_exp >= 9).float().mean())
    return {
        "games": int(len(scores)),
        "mean_score": float(scores.mean()),
        "median_score": float(scores.median()),
        "max_score": float(scores.max()),
        "mean_moves": float(moves.float().mean()),
        "reach": tiles,
    }


@torch.no_grad()
def lookahead_q(net, game: Game, boards, reward_scale: float, gamma: float = 1.0, amp=False,
                chunk: int = 32):
    """2-ply expectimax over the value net: for each move, average over every possible
    spawn (cell x {2,4}) of the best follow-up move's  reward/scale + gamma*V.

    ~100x the cost of greedy, markedly stronger for the same weights. Returns (q, legal)."""
    n = boards.shape[0]
    outs, legals = [], []
    for lo in range(0, n, chunk):
        b = boards[lo:lo + chunk]
        m = b.shape[0]
        after, reward, legal = game.afterstates(b)  # (m,4,16)
        flat = after.reshape(m * 4, 16)
        empty = flat == 0  # (m*4,16)
        k = empty.sum(1).clamp(min=1).float()
        # candidate boards: every empty cell gets a 2 (p=.9) or a 4 (p=.1)
        cand = flat[:, None, :].expand(-1, 16, -1).clone()  # (m*4,16 cells,16)
        eye = torch.eye(16, dtype=torch.bool, device=b.device)
        c2 = cand.masked_scatter(eye[None].expand(m * 4, -1, -1), torch.ones(int(eye.sum()) * m * 4, dtype=cand.dtype, device=b.device))
        c4 = cand.masked_scatter(eye[None].expand(m * 4, -1, -1), torch.full((int(eye.sum()) * m * 4,), 2, dtype=cand.dtype, device=b.device))
        both = torch.stack([c2, c4], 2).reshape(-1, 16)  # (m*4*16*2,16)
        a2, r2, l2 = game.afterstates(both)
        v2 = afterstate_values(net, a2, False, amp)
        q2 = (r2 / reward_scale + gamma * v2).masked_fill(~l2, -1e9)
        best = torch.where(l2.any(1), q2.max(1).values, torch.zeros_like(q2[:, 0]))
        best = best.view(m * 4, 16, 2)
        w = torch.stack([torch.full_like(k, 0.9), torch.full_like(k, 0.1)], 1)[:, None, :] / k[:, None, None]
        ev = (best * w * empty[:, :, None]).sum((1, 2))
        q = (reward / reward_scale + gamma * ev.view(m, 4)).masked_fill(~legal, NEG)
        outs.append(q); legals.append(legal)
    return torch.cat(outs), torch.cat(legals)


@torch.no_grad()
def play_games_lookahead(net, game: Game, n_games: int, reward_scale: float, gamma=1.0, amp=False,
                         max_steps: int = 200_000):
    """Like play_games but every move uses lookahead_q (2-ply)."""
    boards = game.new_boards(n_games)
    alive = torch.ones(n_games, dtype=torch.bool, device=game.device)
    score = torch.zeros(n_games, device=game.device, dtype=torch.float64)
    moves = torch.zeros(n_games, device=game.device, dtype=torch.long)
    for _ in range(max_steps):
        q, legal = lookahead_q(net, game, boards, reward_scale, gamma, amp)
        alive &= legal.any(1)
        if not alive.any():
            break
        a = q.argmax(1)
        nxt, reward, _ = game.step(boards, a)
        boards = torch.where(alive[:, None], nxt, boards)
        score += torch.where(alive, reward, torch.zeros_like(reward)).double()
        moves += alive.long()
    return score.cpu(), boards.long().max(1).values.cpu(), moves.cpu()


@torch.no_grad()
def rollout_q(net, game: Game, boards, reward_scale: float, gamma: float = 1.0, amp=False,
              depth: int = 20, rollouts: int = 32, chunk: int = 8192):
    """Look `depth` moves ahead by sampling: for every move, play `rollouts` futures (random
    spawns, greedy net moves) and average the score collected plus V at the horizon.

    A full expectimax tree that deep is impossible; sampling costs only
    4 * rollouts * depth net calls per move. depth=0 is plain greedy. Returns (q, legal)."""
    after, reward, legal = game.afterstates(boards)
    q0 = reward / reward_scale
    if depth == 0:
        return (q0 + gamma * afterstate_values(net, after, False, amp)).masked_fill(~legal, NEG), legal
    sims = after.reshape(-1, 16).repeat_interleave(rollouts, 0)  # (N*4*R, 16)
    alive = legal.reshape(-1).repeat_interleave(rollouts)
    total = torch.zeros(sims.shape[0], device=sims.device)
    for lo in range(0, sims.shape[0], chunk):
        cur = sims[lo:lo + chunk]
        live = alive[lo:lo + chunk].clone()
        acc = total[lo:lo + chunk]  # a view: updates land in `total`
        disc = gamma
        for d in range(depth):
            state = game.spawn(cur)
            q, lg, nxt, r = q_values(net, game, state, reward_scale, amp=amp, gamma=gamma)
            a = q.argmax(1)
            ar = torch.arange(cur.shape[0], device=cur.device)
            live &= lg.any(1)
            gain = q[ar, a] if d == depth - 1 else r[ar, a] / reward_scale
            acc += torch.where(live, disc * gain, torch.zeros_like(acc))
            cur = nxt[ar, a]
            disc *= gamma
    q = q0 + total.view(boards.shape[0], 4, rollouts).mean(2)
    return q.masked_fill(~legal, NEG), legal


@torch.no_grad()
def play_games_rollout(net, game: Game, n_games: int, reward_scale: float, gamma=1.0, amp=False,
                       depth: int = 20, rollouts: int = 32, max_steps: int = 200_000, log=None):
    """Like play_games but every move is picked by rollout_q."""
    boards = game.new_boards(n_games)
    alive = torch.ones(n_games, dtype=torch.bool, device=game.device)
    score = torch.zeros(n_games, device=game.device, dtype=torch.float64)
    moves = torch.zeros(n_games, device=game.device, dtype=torch.long)
    start = last = time.time()
    for step in range(max_steps):
        q, legal = rollout_q(net, game, boards, reward_scale, gamma, amp, depth, rollouts)
        alive &= legal.any(1)
        if not alive.any():
            break
        nxt, reward, _ = game.step(boards, q.argmax(1))
        boards = torch.where(alive[:, None], nxt, boards)
        score += torch.where(alive, reward, torch.zeros_like(reward)).double()
        moves += alive.long()
        if log and time.time() - last > 60:
            last = time.time()
            log(f"[{(last - start) / 60:5.1f}m] move {step + 1}: {int(alive.sum())}/{n_games} games alive, "
                f"best tile {1 << int(boards.max())}, mean score so far {score.mean().item():,.0f}")
    return score.cpu(), boards.long().max(1).values.cpu(), moves.cpu()

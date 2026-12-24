"""Batched afterstate TD learning.

Thousands of games run in lock-step on one device. Every env step each game moves once, and
n-step transitions (afterstate, score over the next n-1 moves, board n moves later) go into a
replay buffer. A training
step regresses V(afterstate) onto

    target = score_of_next_n-1_moves + max over legal a of  [ reward(a)/scale + V_ema(afterstate(a)) ]     (0 if dead)

computed from the *next* board with a slow EMA copy of the network. The EMA net also plays the
games, so acting and targets agree. Every sample is randomly flipped/rotated (2048 is
symmetric) which multiplies the data by 8.

    python -m ai2048.train --out runs/a --hours 8            # time-budgeted, resumable
    python -m ai2048.train --out runs/smoke --steps 300      # tiny CPU smoke run
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F

from ai2048.agent import afterstate_values, play_games, summarize
from ai2048.game import Game, apply_sym, sym_perms
from ai2048.model import AfterstateNet, NetConfig, export_json, load_json, n_params


@dataclass
class TrainConfig:
    net: NetConfig = field(default_factory=NetConfig)
    games: int = 1024  # games played in parallel
    batch: int = 2048  # samples per gradient step
    updates_per_step: int = 1  # gradient steps per env step (replay ratio)
    buffer: int = 1 << 20  # replay capacity, in transitions
    warmup: int = 20_000  # transitions to collect before training starts
    warmup_steps: int = 0  # ...and env steps: games all start together, so early samples are all openings
    lr: float = 5e-4
    lr_final: float = 2e-5
    lr_warmup_updates: int = 500
    ema: float = 0.005  # per-update EMA rate of the acting/target net
    reward_scale: float = 1000.0
    nstep: int = 10  # moves of real score in each TD target before bootstrapping
    gamma: float = 1.0  # per-move discount; <1 bounds the values and steadies bootstrapping
    epsilon: float = 0.0  # probability of a random legal move (0 = pure greedy)
    huber: float = 1.0
    grad_clip: float = 5.0
    hours: float = 0.0  # wall-clock budget (drives the LR schedule); 0 -> use steps
    steps: int = 0  # env-step budget when hours == 0
    eval_every_min: float = 20.0
    eval_games: int = 256
    final_eval_games: int = 1000
    checkpoint_every_min: float = 5.0
    amp: bool = True  # fp16 autocast on CUDA
    seed: int = 0
    debug: bool = False  # extra diagnostics in every log line


class NStep:
    """Turns the stream of moves into n-step transitions (afterstate, return, later board).

    target(a_t) = r_{t+1} + ... + gamma^(n-2) r_{t+n-1} + gamma^(n-1) * best_q(s_{t+n})

    With 1-step targets future score creeps back one move per target-net refresh; n-step carries it
    n moves at once. A game that dies early flushes everything pending against its dead board
    (best_q = 0). One slot per step of the window, reused as a ring.
    """

    def __init__(self, n: int, games: int, gamma: float, device):
        self.n, self.gamma, self.t = n, gamma, 0
        self.after = torch.zeros(n, games, 16, dtype=torch.uint8, device=device)
        self.ret = torch.zeros(n, games, device=device)
        self.valid = torch.zeros(n, games, dtype=torch.bool, device=device)
        self.slots = torch.arange(n, device=device)

    def step(self, board, reward, after, dead):
        """board: s_t; reward, after: of the move made on s_t (ignored where dead).

        Returns (prev, ret, next, disc) rows that are complete: target = ret + disc * best_q(next)."""
        age = (self.t - self.slots) % self.n
        age[age == 0] = self.n  # this step's slot still holds the entry from n steps ago
        emit = self.valid & ((age == self.n)[:, None] | dead[None, :])
        slot, game = emit.nonzero(as_tuple=True)
        disc = self.gamma ** (age[slot] - 1).float()
        out = (self.after[slot, game], self.ret[slot, game], board[game], disc)
        self.valid &= ~emit
        # the move made now counts towards every older pending entry
        self.ret += self.gamma ** (age - 1).float()[:, None] * reward[None, :] * self.valid
        j = self.t % self.n
        self.after[j] = after.to(torch.uint8)
        self.ret[j] = 0
        self.valid[j] = ~dead
        self.t += 1
        return out


class Replay:
    """Fixed-size ring buffer of n-step transitions, kept on the device."""

    def __init__(self, capacity: int, device):
        self.prev = torch.zeros(capacity, 16, dtype=torch.uint8, device=device)
        self.next = torch.zeros(capacity, 16, dtype=torch.uint8, device=device)
        self.ret = torch.zeros(capacity, device=device)
        self.disc = torch.zeros(capacity, device=device)
        self.cap, self.size, self.pos = capacity, 0, 0

    def add(self, prev: torch.Tensor, ret: torch.Tensor, nxt: torch.Tensor, disc: torch.Tensor):
        n = prev.shape[0]
        idx = (self.pos + torch.arange(n, device=prev.device)) % self.cap
        self.prev[idx] = prev.to(torch.uint8)
        self.next[idx] = nxt.to(torch.uint8)
        self.ret[idx] = ret
        self.disc[idx] = disc
        self.pos = (self.pos + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def sample(self, k: int, gen: torch.Generator):
        i = torch.randint(0, self.size, (k,), device=self.prev.device, generator=gen)
        return self.prev[i], self.ret[i], self.next[i], self.disc[i]


def lr_at(cfg: TrainConfig, progress: float, updates: int) -> float:
    cos = cfg.lr_final + 0.5 * (cfg.lr - cfg.lr_final) * (1 + math.cos(math.pi * min(progress, 1)))
    return cos * min(1.0, (updates + 1) / cfg.lr_warmup_updates)


def tile_hist(max_exps: list[int]) -> str:
    if not max_exps:
        return "-"
    out = []
    for e in (9, 10, 11, 12, 13):
        out.append(f">={1 << e}:{100 * sum(m >= e for m in max_exps) / len(max_exps):.0f}%")
    return " ".join(out)


def train(cfg: TrainConfig, out_dir: str, resume: bool = True, device: str | None = None, log=print,
          init: str | None = None):
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    game = Game(dev, seed=cfg.seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(cfg.seed + 1)
    perms = sym_perms(dev)
    use_amp = cfg.amp and dev.type == "cuda"

    net = AfterstateNet(cfg.net).to(dev)  # online net: receives gradients
    if init:  # start from an exported model (e.g. a distilled one); a checkpoint below wins
        net.load_state_dict(load_json(init)[0].state_dict())
    ema = copy.deepcopy(net).eval()  # slow copy: plays the games, produces TD targets
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    st = {"elapsed": 0.0, "env_steps": 0, "updates": 0, "episodes": 0, "last_eval": 0.0}
    last_path = os.path.join(out_dir, "last.pt")
    if resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); st.update(ck["state"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        log(f"resumed from {last_path}: {st['env_steps']} steps, {st['elapsed'] / 60:.1f} min trained")
    log(f"device={dev} params={n_params(net):,} amp={use_amp} games={cfg.games} batch={cfg.batch}")

    buf = Replay(cfg.buffer, dev)
    boards = game.new_boards(cfg.games)
    nstep = NStep(cfg.nstep, cfg.games, cfg.gamma, dev)
    ep_score = torch.zeros(cfg.games, dtype=torch.float64, device=dev)
    recent_score, recent_tile = deque(maxlen=500), deque(maxlen=500)
    ar = torch.arange(cfg.games, device=dev)
    budget = cfg.hours * 3600.0
    total_steps = cfg.steps
    metrics_log: list[dict] = []
    loss_ema = None
    best_mean = -1.0
    dbg = {"pred": 0.0, "tgt": 0.0, "tmax": 0.0, "gn": 0.0, "n": 0, "t_env": 0.0, "t_train": 0.0}

    def save_ckpt():
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "state": st, "cfg": asdict(cfg)},
                   last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)

    def target_values(nxt: torch.Tensor) -> torch.Tensor:
        after, reward, legal = game.afterstates(nxt)
        v = afterstate_values(ema, after, amp=use_amp)
        q = (reward / cfg.reward_scale + cfg.gamma * v).masked_fill(~legal, -1e9)
        return torch.where(legal.any(1), q.max(1).values, torch.zeros_like(q[:, 0]))

    t0 = time.time() - st["elapsed"]
    t_log = t_ckpt = time.time()
    steps_at_log = st["env_steps"]
    while True:
        st["elapsed"] = time.time() - t0
        progress = st["elapsed"] / budget if budget > 0 else st["env_steps"] / max(total_steps, 1)
        if progress >= 1.0:
            break

        t_a = time.time()
        # ---- 1. every game takes one move
        with torch.no_grad():
            after, reward, legal = game.afterstates(boards)
            v = afterstate_values(ema, after, amp=use_amp)
            q = (reward / cfg.reward_scale + cfg.gamma * v).masked_fill(~legal, -1e9)
            act = q.argmax(1)
            if cfg.epsilon > 0:
                rnd = torch.multinomial(legal.float() + 1e-9, 1, generator=gen).squeeze(1)
                act = torch.where(torch.rand(cfg.games, device=dev, generator=gen) < cfg.epsilon, rnd, act)
            dead = ~legal.any(1)

            move_reward = torch.where(dead, torch.zeros_like(reward[:, 0]), reward[ar, act])
            ep_score += move_reward.double()
            chosen = after[ar, act]
            done = nstep.step(boards, move_reward / cfg.reward_scale, chosen, dead)
            if done[0].shape[0]:
                buf.add(*done)
            boards = game.spawn(chosen)
            if dead.any():
                fin = dead.nonzero().squeeze(1)
                recent_score.extend(ep_score[fin].tolist())
                recent_tile.extend(after[fin, 0].long().max(1).values.tolist())
                st["episodes"] += int(fin.numel())
                ep_score[fin] = 0
                boards[fin] = game.new_boards(int(fin.numel()), boards.dtype)
        st["env_steps"] += 1
        if cfg.debug:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dbg["t_env"] += time.time() - t_a
            t_b = time.time()

        # ---- 2. gradient steps
        ready = buf.size >= cfg.warmup and st["env_steps"] >= cfg.warmup_steps
        if ready:
            for _ in range(cfg.updates_per_step):
                p, ret, nx, disc = buf.sample(cfg.batch, gen)
                sid = torch.randint(0, 8, (cfg.batch,), device=dev, generator=gen)
                p, nx = apply_sym(p, sid, perms), apply_sym(nx, sid, perms)
                with torch.no_grad():
                    target = ret + disc * target_values(nx)
                lr = lr_at(cfg, progress, st["updates"])
                for g in opt.param_groups:
                    g["lr"] = lr
                with torch.autocast(device_type=dev.type, enabled=use_amp):
                    pred = net(p)
                loss = F.huber_loss(pred.float(), target, delta=cfg.huber)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                with torch.no_grad():
                    for pe, pn in zip(ema.parameters(), net.parameters()):
                        pe.lerp_(pn, cfg.ema)
                st["updates"] += 1
                if cfg.debug and st["updates"] % 20 == 0:
                    dbg["pred"] += pred.float().mean().item(); dbg["tgt"] += target.mean().item()
                    dbg["tmax"] = max(dbg["tmax"], target.max().item()); dbg["gn"] += float(gn); dbg["n"] += 1
                if st["updates"] % 20 == 0:
                    lv = loss.item()
                    loss_ema = lv if loss_ema is None else 0.98 * loss_ema + 0.02 * lv

        if cfg.debug and ready:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dbg["t_train"] += time.time() - t_b
        now = time.time()
        # ---- 3. logging / eval / checkpoint
        if now - t_log > (10 if cfg.debug else 30):
            sps = (st["env_steps"] - steps_at_log) / (now - t_log)
            ms = sum(recent_score) / max(len(recent_score), 1)
            eta = (budget - st["elapsed"]) / 60 if budget > 0 else (total_steps - st["env_steps"]) / max(sps, 1e-9) / 60
            log(f"[{st['elapsed'] / 60:6.1f}m] step {st['env_steps']:>8} upd {st['updates']:>8} "
                f"loss {loss_ema or 0:.4f} lr {lr_at(cfg, progress, st['updates']):.1e} "
                f"games/s {sps * cfg.games:,.0f} | train score {ms:,.0f} {tile_hist(list(recent_tile))} "
                f"| eta {eta:.0f}m")
            if cfg.debug:
                k = max(dbg["n"], 1)
                mem = f" gpu_mem {torch.cuda.max_memory_allocated() / 2**30:.2f}GB" if dev.type == "cuda" else ""
                log(f"  [debug] V_pred {dbg['pred'] / k:.3f} target {dbg['tgt'] / k:.3f} (max {dbg['tmax']:.2f}) "
                    f"grad_norm {dbg['gn'] / k:.3f} buffer {buf.size:,} episodes {st['episodes']:,} "
                    f"time env {dbg['t_env']:.0f}s train {dbg['t_train']:.0f}s{mem}")
                dbg.update(pred=0.0, tgt=0.0, tmax=0.0, gn=0.0, n=0)
            t_log, steps_at_log = now, st["env_steps"]
        if cfg.eval_every_min > 0 and st["elapsed"] - st["last_eval"] > cfg.eval_every_min * 60:
            st["last_eval"] = st["elapsed"]
            r = summarize(*play_games(ema, game, cfg.eval_games, cfg.reward_scale, amp=use_amp, gamma=cfg.gamma))
            r["minutes"] = st["elapsed"] / 60
            metrics_log.append(r)
            if r["mean_score"] > best_mean:  # keep the best-so-far weights: TD can wobble late
                best_mean = r["mean_score"]
                export_json(copy.deepcopy(ema).cpu(), os.path.join(out_dir, "best_model.json"),
                            cfg.reward_scale, {"eval_greedy": r, "minutes": r["minutes"]}, gamma=cfg.gamma)
            log(f"  EVAL {r['games']} greedy games: mean {r['mean_score']:,.0f} reach {r['reach']}")
            save_ckpt()
        if now - t_ckpt > cfg.checkpoint_every_min * 60:
            save_ckpt()
            t_ckpt = now

    # ---- finish: final eval, checkpoint, export
    save_ckpt()
    log(f"training done: {st['env_steps']} env steps, {st['updates']} updates, {st['elapsed'] / 60:.1f} min")
    res = summarize(*play_games(ema, game, cfg.final_eval_games, cfg.reward_scale, amp=use_amp, gamma=cfg.gamma))
    log(f"FINAL greedy ({res['games']} games): mean {res['mean_score']:,.0f} reach {res['reach']}")
    meta = {"eval_greedy": res, "train": {k: st[k] for k in ("env_steps", "updates", "episodes")},
            "minutes": st["elapsed"] / 60, "config": asdict(cfg)}
    export_json(ema.cpu(), os.path.join(out_dir, "model.json"), cfg.reward_scale, meta, gamma=cfg.gamma)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"final": res, "history": metrics_log, "config": asdict(cfg)}, f, indent=1)
    log(f"wrote {out_dir}/model.json")
    return ema, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--hours", type=float, default=0.0, help="wall-clock budget; drives the LR schedule")
    ap.add_argument("--steps", type=int, default=0, help="env steps, when --hours is 0")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--games", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--updates-per-step", type=int, default=1)
    ap.add_argument("--buffer", type=int, default=1 << 20)
    ap.add_argument("--warmup", type=int, default=20_000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-final", type=float, default=2e-5)
    ap.add_argument("--ema", type=float, default=0.005)
    ap.add_argument("--nstep", type=int, default=10)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--epsilon", type=float, default=0.0)
    ap.add_argument("--eval-every-min", type=float, default=20.0)
    ap.add_argument("--eval-games", type=int, default=256)
    ap.add_argument("--final-eval-games", type=int, default=1000)
    ap.add_argument("--debug", action="store_true", help="extra diagnostics in the log")
    ap.add_argument("--init", default=None, help="model.json to fine-tune (sets the net size and reward scale)")
    ap.add_argument("--warmup-steps", type=int, default=None,
                    help="moves to play before training (default 20000 with --init, else 0)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if a.hours <= 0 and a.steps <= 0:
        ap.error("give --hours or --steps")
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = TrainConfig(
        net=NetConfig(a.width, a.blocks, a.hidden), games=a.games, batch=a.batch,
        updates_per_step=a.updates_per_step, buffer=a.buffer, warmup=a.warmup, lr=a.lr,
        lr_final=a.lr_final, ema=a.ema, gamma=a.gamma, nstep=a.nstep, epsilon=a.epsilon, hours=a.hours, steps=a.steps,
        eval_every_min=a.eval_every_min, eval_games=a.eval_games,
        final_eval_games=a.final_eval_games, amp=not a.no_amp, seed=a.seed, debug=a.debug)
    if a.init:
        init_net, cfg.reward_scale, _ = load_json(a.init)
        cfg.net = init_net.cfg
    # A trained net that only sees openings at first forgets how to play the rest of the game.
    cfg.warmup_steps = a.warmup_steps if a.warmup_steps is not None else (20_000 if a.init else 0)
    train(cfg, a.out, resume=not a.no_resume, device=a.device, init=a.init)


if __name__ == "__main__":
    main()

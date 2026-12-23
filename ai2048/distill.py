"""Teach the neural net from the n-tuple network (distillation).

Learning value from scratch by TD is slow for a deep net. The n-tuple network already knows it, so
the net simply copies it: games run on the GPU, and for sampled boards the net is trained to
  * rank the four moves the way the teacher does (soft cross-entropy), and
  * predict the teacher's value of each afterstate (Huber), so TD can continue from here.
Moves are chosen by the teacher at first and more and more by the student, so the student also
sees (and gets labels for) the positions its own mistakes lead to.

    python -m ai2048.distill --teacher weights.bin --out runs/d --hours 6
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from ai2048.agent import play_games, summarize
from ai2048.game import Game, apply_sym, sym_perms
from ai2048.model import AfterstateNet, NetConfig, export_json, n_params
from ai2048.teacher import NTupleTeacher


class Boards:
    """Ring buffer of positions (uint8, on the device)."""

    def __init__(self, capacity: int, device):
        self.data = torch.zeros(capacity, 16, dtype=torch.uint8, device=device)
        self.cap, self.size, self.pos = capacity, 0, 0

    def add(self, b: torch.Tensor):
        i = (self.pos + torch.arange(b.shape[0], device=b.device)) % self.cap
        self.data[i] = b
        self.pos = (self.pos + b.shape[0]) % self.cap
        self.size = min(self.size + b.shape[0], self.cap)

    def sample(self, k: int, gen):
        return self.data[torch.randint(0, self.size, (k,), device=self.data.device, generator=gen)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="weights.bin from ntuple/ntuple train")
    ap.add_argument("--out", default="runs/distill")
    ap.add_argument("--hours", type=float, required=True)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1024, help="boards per gradient step (4 afterstates each)")
    ap.add_argument("--updates-per-step", type=int, default=4)
    ap.add_argument("--buffer", type=int, default=4_000_000)
    ap.add_argument("--warmup-steps", type=int, default=3000, help="teacher-only moves before training")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reward-scale", type=float, default=10_000.0)
    ap.add_argument("--temperature", type=float, default=500.0, help="points; softness of the move targets")
    ap.add_argument("--eval-every-min", type=float, default=30.0)
    ap.add_argument("--eval-games", type=int, default=128)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = dev.type == "cuda" and not a.no_amp
    torch.manual_seed(a.seed)
    game = Game(dev, seed=a.seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed + 1)
    perms = sym_perms(dev)
    teacher = NTupleTeacher.load(a.teacher, dev)
    net = AfterstateNet(NetConfig(a.width, a.blocks, a.hidden)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    st = {"elapsed": 0.0, "updates": 0, "last_eval": 0.0, "best": -1.0}
    ckpt = os.path.join(a.out, "last.pt")
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        st.update(ck["state"])
        print(f"resumed: {st['elapsed'] / 60:.0f} min, {st['updates']} updates", flush=True)
    print(f"device={dev} params={n_params(net):,} amp={amp}", flush=True)

    buf = Boards(a.buffer, dev)
    boards = game.new_boards(a.games)
    ar = torch.arange(a.games, device=dev)

    def student_q(after, reward, legal):  # in points
        with torch.autocast(device_type=dev.type, enabled=amp):
            v = net(after.reshape(-1, 16))
        v = v.float().view(after.shape[0], 4)
        return (reward + v * a.reward_scale).masked_fill(~legal, -1e9), v

    @torch.no_grad()
    def advance(beta: float):
        after, reward, legal = game.afterstates(boards)
        buf.add(boards[legal.any(1)])
        act = teacher.q(after, reward, legal).argmax(1)
        if beta < 1:
            mine = student_q(after, reward, legal)[0].argmax(1)
            act = torch.where(torch.rand(a.games, device=dev, generator=gen) < beta, act, mine)
        nxt = game.spawn(after[ar, act])
        dead = ~legal.any(1)
        if dead.any():
            fin = dead.nonzero().squeeze(1)
            nxt[fin] = game.new_boards(int(fin.numel()), nxt.dtype)
        boards.copy_(nxt)

    t = time.time()
    for _ in range(a.warmup_steps):  # fills the buffer with every stage of the game
        advance(1.0)
    print(f"warmup: {buf.size:,} positions in {time.time() - t:.0f}s, best tile now {1 << int(boards.max())}", flush=True)

    def save():
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "state": st}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    def evaluate(n):
        r = summarize(*play_games(net, game, n, a.reward_scale, amp=amp))
        r["minutes"] = st["elapsed"] / 60
        export_json(net, os.path.join(a.out, "model.json"), a.reward_scale, {"eval_greedy": r})
        if r["mean_score"] > st["best"]:
            st["best"] = r["mean_score"]
            export_json(net, os.path.join(a.out, "best_model.json"), a.reward_scale, {"eval_greedy": r})
        return r

    budget = a.hours * 3600
    t0 = time.time() - st["elapsed"]
    t_log = t_ckpt = time.time()
    loss_sum, agree_sum, seen = 0.0, 0.0, 0
    while True:
        st["elapsed"] = time.time() - t0
        p = st["elapsed"] / budget
        if p >= 1:
            break
        advance(max(0.1, 1.0 - p / 0.3))  # teacher moves 100% -> 10% over the first 30% of the run
        for _ in range(a.updates_per_step):
            b = buf.sample(a.batch, gen)
            b = apply_sym(b, torch.randint(0, 8, (a.batch,), device=dev, generator=gen), perms)
            after, reward, legal = game.afterstates(b)
            with torch.no_grad():
                tq = teacher.q(after, reward, legal)
                tv = (tq - reward) / a.reward_scale
                target = torch.softmax(tq / a.temperature, 1)
            sq, sv = student_q(after, reward, legal)
            rank = -(target * torch.log_softmax(sq / a.temperature, 1)).sum(1).mean()
            value = F.huber_loss(sv[legal], tv[legal])
            loss = rank + value
            lr = a.lr * min(1.0, (st["updates"] + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p)))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            st["updates"] += 1
            if st["updates"] % 20 == 0:
                loss_sum += loss.item(); seen += 1
                agree_sum += (sq.argmax(1) == tq.argmax(1)).float().mean().item()
        now = time.time()
        if now - t_log > 30 and seen:
            print(f"[{st['elapsed'] / 60:6.1f}m] upd {st['updates']:>8} loss {loss_sum / seen:.3f} "
                  f"same move as teacher {100 * agree_sum / seen:.1f}% lr {lr:.1e}", flush=True)
            loss_sum, agree_sum, seen, t_log = 0.0, 0.0, 0, now
        if a.eval_every_min > 0 and st["elapsed"] - st["last_eval"] > a.eval_every_min * 60:
            st["last_eval"] = st["elapsed"]
            r = evaluate(a.eval_games)
            print(f"  EVAL net alone, {r['games']} games: mean {r['mean_score']:,.0f} reach {r['reach']}", flush=True)
            save()
        if now - t_ckpt > 300:
            save(); t_ckpt = now
    save()
    r = evaluate(max(a.eval_games, 1) * 2)
    print(f"FINAL net alone, {r['games']} games: mean {r['mean_score']:,.0f} reach {r['reach']}", flush=True)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(r, f, indent=1)


if __name__ == "__main__":
    main()

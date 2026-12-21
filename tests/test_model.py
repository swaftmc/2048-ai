import numpy as np
import torch

from ai2048.agent import play_games, q_values, summarize
from ai2048.game import Game
from ai2048.model import AfterstateNet, NetConfig, export_json, load_json
from ai2048.train import TrainConfig, train


def randomised(cfg=NetConfig(width=8, blocks=2, hidden=16), seed=0):
    torch.manual_seed(seed)
    net = AfterstateNet(cfg)
    for p in net.parameters():  # zero-init layers would hide bugs; make every weight matter
        p.data.normal_(0, 0.2)
    return net.eval()


def test_export_roundtrip(tmp_path):
    net = randomised()
    path = str(tmp_path / "m.json")
    export_json(net, path, 1000.0, {"note": "x"})
    net2, scale, meta = load_json(path)
    x = torch.randint(0, 12, (50, 16))
    assert scale == 1000.0 and meta == {"note": "x", "gamma": 1.0}
    assert torch.allclose(net(x), net2(x), atol=1e-6)


def test_greedy_prefers_the_higher_value_move():
    g = Game(seed=0)
    net = randomised()
    boards = g.new_boards(8)
    q, legal, after, reward = q_values(net, g, boards, 1000.0)
    for i in range(8):
        for d in range(4):
            if legal[i, d]:
                want = reward[i, d] / 1000.0 + net(after[i, d][None])[0]
                assert abs(q[i, d].item() - want.item()) < 1e-5
            else:
                assert q[i, d] < -1e8


def test_play_games_finishes():
    g = Game(seed=0)
    s, m, mv = play_games(randomised(), g, 8, 1000.0)
    assert (mv > 5).all() and (s > 0).all()
    assert summarize(s, m, mv)["games"] == 8


def test_training_smoke_and_resume(tmp_path):
    cfg = TrainConfig(net=NetConfig(8, 1, 16), games=32, batch=64, warmup=100, buffer=4096,
                      steps=60, eval_every_min=0, final_eval_games=8, amp=False, lr_warmup_updates=10)
    out = str(tmp_path / "run")
    train(cfg, out, device="cpu", log=lambda *_: None)
    assert (tmp_path / "run" / "model.json").exists() and (tmp_path / "run" / "last.pt").exists()
    # resuming a finished run must not crash and must keep the weights
    net1, _, _ = load_json(str(tmp_path / "run" / "model.json"))
    train(cfg, out, device="cpu", log=lambda *_: None)
    net2, _, _ = load_json(str(tmp_path / "run" / "model.json"))
    x = torch.randint(0, 12, (10, 16))
    assert torch.allclose(net1(x), net2(x), atol=1e-6)


def test_lookahead_matches_bruteforce():
    from ai2048.agent import lookahead_q
    from ai2048.game import reference_move
    net = randomised()
    g = Game(seed=0)
    boards = g.new_boards(3).long()
    for _ in range(6):
        boards = g.step(boards, torch.randint(0, 4, (3,)))[0].long()
    q, legal = lookahead_q(net, g, boards, 1000.0, 0.9, chunk=2)
    for i in range(3):
        b = boards[i].tolist()
        for d in range(4):
            if not legal[i, d]:
                continue
            a1, r1 = reference_move(b, d)
            empt = [c for c in range(16) if a1[c] == 0]
            ev = 0.0
            for c in empt:
                for tile, p in ((1, 0.9), (2, 0.1)):
                    nb = list(a1); nb[c] = tile
                    best = None
                    for d2 in range(4):
                        a2, r2 = reference_move(nb, d2)
                        if a2 != nb:
                            v = r2 / 1000.0 + 0.9 * net(torch.tensor([a2])).item()
                            best = v if best is None else max(best, v)
                    ev += p / len(empt) * (best or 0.0)
            assert abs(q[i, d].item() - (r1 / 1000.0 + 0.9 * ev)) < 1e-4

"""Python <-> JavaScript parity. The browser must play exactly the game the net was trained on."""
import json
import shutil
import subprocess

import pytest
import torch

from ai2048.game import Game, is_dead
from ai2048.model import AfterstateNet, NetConfig, export_json
from tests.test_game import random_boards

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run_node(tmp_path, boards, net_doc=None):
    p = tmp_path / "vec.json"
    p.write_text(json.dumps({"boards": boards, "net": net_doc}))
    r = subprocess.run(["node", "tests/web_parity.js", str(p)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_rules_net_and_search_match_python(tmp_path):
    torch.manual_seed(0)
    net = AfterstateNet(NetConfig(8, 2, 16)).eval()
    for p in net.parameters():
        p.data.normal_(0, 0.3)
    export_json(net, str(tmp_path / "m.json"), 1000.0)
    doc = json.loads((tmp_path / "m.json").read_text())

    boards = random_boards(400, seed=11) + [[0] * 16]
    out = run_node(tmp_path, boards, doc)

    g = Game(seed=0)
    after, reward, legal = g.afterstates(torch.tensor(boards))
    for i in range(len(boards)):
        js = out["moves"][i]
        assert js["after"] == after[i].tolist(), boards[i]
        assert js["reward"] == reward[i].tolist()
        assert js["legal"] == legal[i].tolist()
        for d in range(4):  # animation path == table path
            s = out["slide"][i][d]
            assert s["board"] == after[i, d].tolist() and s["reward"] == reward[i, d].item()
            assert s["moved"] == bool(legal[i, d])

    want = net(torch.tensor(boards)).tolist()
    for a, b in zip(out["values"], want):
        assert abs(a - b) < 1e-3 * max(1, abs(b)), (a, b)

    for s, b, lg in zip(out["search"], boards, legal.tolist()):  # search only ever picks a legal move
        if any(lg):
            assert s["move"] >= 0 and lg[s["move"]]
        else:
            assert s["move"] == -1

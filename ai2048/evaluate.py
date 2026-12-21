"""Measure a trained model: play greedy games and report score / tile statistics.

    python -m ai2048.evaluate runs/a/model.json --games 500
    python -m ai2048.evaluate runs/a/model.json --games 200 --tta     # average 8 symmetries
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from ai2048.agent import play_games, play_games_lookahead, summarize
from ai2048.game import Game
from ai2048.model import load_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="model.json written by ai2048.train")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--tta", action="store_true", help="symmetry-averaged values (8x slower)")
    ap.add_argument("--lookahead", action="store_true", help="2-ply expectimax over the net (much slower, stronger)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args(argv)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net, scale, meta = load_json(a.model)
    net = net.to(dev)
    t = time.time()
    g = Game(dev, seed=a.seed)
    gm = meta.get("gamma", 1.0)
    if a.lookahead:
        res = summarize(*play_games_lookahead(net, g, a.games, scale, gm))
    else:
        res = summarize(*play_games(net, g, a.games, scale, tta=a.tta, gamma=gm))
    res["lookahead"] = a.lookahead
    res["tta"] = a.tta
    res["seconds"] = round(time.time() - t, 1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

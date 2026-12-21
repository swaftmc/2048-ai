"""Afterstate value network and its export format.

V(afterstate) ~ expected future score (merge points still to come, divided by reward_scale).
A move is chosen greedily: argmax_a  reward(a)/reward_scale + V(afterstate(a)).

The net is a small ResNet over the 4x4 board with a one-hot tile-exponent input and no
normalisation layers (so the browser can run it with plain loops). Residual branches end in a
zero-initialised conv, which keeps a deep stack trainable without BatchNorm.
"""
from __future__ import annotations

import base64
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_EXP = 16  # one-hot channels: exponent 0 (empty) .. 15


@dataclass
class NetConfig:
    width: int = 64
    blocks: int = 3
    hidden: int = 256


class ResBlock(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.c1 = nn.Conv2d(w, w, 3, padding=1)
        self.c2 = nn.Conv2d(w, w, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class AfterstateNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        self.cfg = cfg or NetConfig()
        w = self.cfg.width
        self.stem = nn.Conv2d(N_EXP, w, 3, padding=1)
        self.blocks = nn.ModuleList(ResBlock(w) for _ in range(self.cfg.blocks))
        self.fc1 = nn.Linear(w * 16, self.cfg.hidden)
        self.fc2 = nn.Linear(self.cfg.hidden, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        """boards: (B,16) integer exponents -> (B,) values (always float32)."""
        x = F.one_hot(boards.long(), N_EXP).to(self.stem.weight.dtype)
        x = x.view(-1, 4, 4, N_EXP).permute(0, 3, 1, 2)
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x)
        h = F.relu(self.fc1(F.relu(x).flatten(1)))
        with torch.autocast(device_type=h.device.type, enabled=False):
            return self.fc2(h.float()).squeeze(-1)


def n_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


# --------------------------------------------------------------------------- export
FORMAT = "2048-afterstate-net"


def export_json(net: AfterstateNet, path: str, reward_scale: float, meta: dict | None = None,
                gamma: float = 1.0):
    """Write weights in a form the browser (web/nn.js) loads: float32, base64, torch layout."""
    tensors = {}
    for name, p in net.state_dict().items():
        a = p.detach().cpu().float().numpy().astype("<f4")
        tensors[name] = {"shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode()}
    doc = {
        "format": FORMAT,
        "version": 1,
        "arch": asdict(net.cfg),
        "reward_scale": reward_scale,
        "gamma": gamma,
        "meta": meta or {},
        "tensors": tensors,
    }
    with open(path, "w") as f:
        json.dump(doc, f, separators=(",", ":"))


def load_json(path: str) -> tuple[AfterstateNet, float, dict]:
    """-> (net, reward_scale, meta); meta['gamma'] holds the discount."""
    with open(path) as f:
        doc = json.load(f)
    assert doc["format"] == FORMAT, f"not a {FORMAT} file"
    net = AfterstateNet(NetConfig(**doc["arch"]))
    sd = {
        k: torch.from_numpy(
            np.frombuffer(base64.b64decode(t["data"]), dtype="<f4").reshape(t["shape"]).copy()
        )
        for k, t in doc["tensors"].items()
    }
    net.load_state_dict(sd)
    meta = dict(doc.get("meta", {}))
    meta["gamma"] = doc.get("gamma", 1.0)
    return net.eval(), doc["reward_scale"], meta

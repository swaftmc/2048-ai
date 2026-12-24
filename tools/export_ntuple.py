"""Pack a trained n-tuple checkpoint into the compact file the web page imports.

    python tools/export_ntuple.py runs/nt/weights.bin ntuple_model.bin.gz

Format (gzip): one JSON header line, padded to an even length, then int16 little-endian weights.
"""
import gzip
import json
import os
import sys

import numpy as np

TABLE = 16**6
N_WEIGHTS = 4 * TABLE  # small layout: 4 patterns, 1 stage
BIG = 16 * TABLE  # big layout: 8 patterns, 2 stages (checkpoint also holds E and A)


def pack(weights: np.ndarray, meta: dict, patterns: int = 4, stages: int = 1) -> bytes:
    scale = max(1.0, float(np.abs(weights).max()) / 32000.0)
    q = np.round(weights / np.float32(scale)).astype("<i2")
    head = json.dumps({"format": "2048-ntuple", "scale": scale, "patterns": patterns, "stages": stages, "meta": meta})
    if len(head) % 2 == 0:
        head += " "
    return gzip.compress(head.encode() + b"\n" + q.tobytes(), 6)


def read(src: str) -> tuple[np.ndarray, int, int]:
    """-> (weights, patterns, stages), recognised by file size."""
    floats = os.path.getsize(src) // 4
    if floats in (N_WEIGHTS, 3 * N_WEIGHTS):
        return np.fromfile(src, dtype="<f4", count=N_WEIGHTS), 4, 1  # learning-rate state dropped
    assert floats == 3 * BIG, f"{src} is not an n-tuple checkpoint"
    w = np.fromfile(src, dtype="<f4", count=BIG)
    seen = np.fromfile(src, dtype="<f4", count=BIG // 2, offset=(2 * BIG + BIG // 2) * 4)  # late-stage A
    late = w[BIG // 2:]
    untouched = seen == 0
    late[untouched] = w[: BIG // 2][untouched]  # never trained: use the early-stage weight
    return w, 8, 2


def main(src: str, dst: str, meta_json: str | None = None):
    w, patterns, stages = read(src)
    meta = json.loads(open(meta_json).read()) if meta_json else {}
    data = pack(w, meta, patterns, stages)
    with open(dst, "wb") as f:
        f.write(data)
    print(f"wrote {dst} ({len(data) / 2**20:.1f} MB)")


if __name__ == "__main__":
    main(*sys.argv[1:])

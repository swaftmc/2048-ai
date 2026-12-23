"""Pack a trained n-tuple checkpoint into the compact file the web page imports.

    python tools/export_ntuple.py runs/nt/weights.bin ntuple_model.bin.gz

Format (gzip): one JSON header line, padded to an even length, then int16 little-endian weights.
"""
import gzip
import json
import sys

import numpy as np

N_WEIGHTS = 4 * 16**6


def pack(weights: np.ndarray, meta: dict) -> bytes:
    scale = max(1.0, float(np.abs(weights).max()) / 32000.0)
    q = np.round(weights / scale).astype("<i2")
    head = json.dumps({"format": "2048-ntuple", "scale": scale, "meta": meta})
    if len(head) % 2 == 0:
        head += " "
    return gzip.compress(head.encode() + b"\n" + q.tobytes(), 6)


def main(src: str, dst: str, meta_json: str | None = None):
    w = np.fromfile(src, dtype="<f4", count=N_WEIGHTS)  # the learning-rate state after it is dropped
    assert w.size == N_WEIGHTS, f"{src} is too short to be an n-tuple checkpoint"
    meta = json.loads(open(meta_json).read()) if meta_json else {}
    data = pack(w, meta)
    with open(dst, "wb") as f:
        f.write(data)
    print(f"wrote {dst} ({len(data) / 2**20:.1f} MB)")


if __name__ == "__main__":
    main(*sys.argv[1:])

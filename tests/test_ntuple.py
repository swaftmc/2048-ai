"""C++ trainer <-> browser parity for the n-tuple network. Lightweight: no training."""
import gzip
import json
import random
import shutil
import subprocess

import numpy as np
import pytest

from tools.export_ntuple import pack

pytestmark = pytest.mark.skipif(not (shutil.which("g++") and shutil.which("node")), reason="needs g++ and node")

JS = """
require('./web/game.js'); require('./web/ntuple.js');
const A = globalThis.AI2048, boards = JSON.parse(process.argv[1]);
const w = new Int16Array(4 * 2 ** 24);
for (let i = 0; i < w.length; i++) w[i] = (Math.imul(i, 2654435761) >>> 0) % 201 - 100;
const net = new A.NTuple({ format: '2048-ntuple', scale: 1 }, w);
console.log(JSON.stringify(boards.map((b) => [net.value(Uint8Array.from(b)), net.choose(Uint8Array.from(b)).move])));
"""


def test_cpp_and_js_values_agree(tmp_path):
    exe = tmp_path / "ntuple"
    subprocess.run(["g++", "-O2", "-pthread", "-std=c++17", "ntuple/ntuple.cpp", "-o", str(exe)], check=True)
    rnd = random.Random(0)
    boards = [[rnd.randint(0, 15) if rnd.random() < 0.6 else 0 for _ in range(16)] for _ in range(50)]
    ints = "\n".join(str(sum(v << (4 * i) for i, v in enumerate(b))) for b in boards)
    cpp = subprocess.run([str(exe), "value", "@test"], input=ints, capture_output=True, text=True, check=True)
    js = subprocess.run(["node", "-e", JS, json.dumps(boards)], capture_output=True, text=True, check=True)
    assert [r[0] for r in json.loads(js.stdout)] == [float(x) for x in cpp.stdout.split()]


def test_export_header_and_payload():
    w = np.array([0.0, 100000.0, -100000.0, 7.0], dtype=np.float32)
    raw = gzip.decompress(pack(w, {"a": 1}))
    end = raw.index(b"\n")
    head = json.loads(raw[:end])
    assert (end + 1) % 2 == 0 and head["meta"] == {"a": 1}
    q = np.frombuffer(raw[end + 1:], dtype="<i2")
    assert np.allclose(q * head["scale"], w, atol=head["scale"])


def test_torch_teacher_matches_cpp(tmp_path):
    import torch

    from ai2048.teacher import N_WEIGHTS, NTupleTeacher

    exe = tmp_path / "ntuple"
    subprocess.run(["g++", "-O2", "-pthread", "-std=c++17", "ntuple/ntuple.cpp", "-o", str(exe)], check=True)
    i = np.arange(N_WEIGHTS, dtype=np.uint64)
    w = (((i * 2654435761) & 0xFFFFFFFF) % 201).astype(np.float32) - 100  # same fill as `value @test`
    rnd = random.Random(1)
    boards = [[rnd.randint(0, 15) for _ in range(16)] for _ in range(50)]
    ints = "\n".join(str(sum(v << (4 * k) for k, v in enumerate(b))) for b in boards)
    cpp = subprocess.run([str(exe), "value", "@test"], input=ints, capture_output=True, text=True, check=True)
    got = NTupleTeacher(w).value(torch.tensor(boards)).tolist()
    assert got == [float(x) for x in cpp.stdout.split()]


def test_big_layout_cpp_and_js_agree(tmp_path):
    exe = tmp_path / "ntuple"
    subprocess.run(["g++", "-O2", "-pthread", "-std=c++17", "ntuple/ntuple.cpp", "-o", str(exe)], check=True)
    rnd = random.Random(2)
    boards = [[rnd.randint(0, 15) if rnd.random() < 0.6 else 0 for _ in range(16)] for _ in range(30)]
    boards += [[rnd.randint(0, 13) for _ in range(16)] for _ in range(30)]  # early stage
    ints = "\n".join(str(sum(v << (4 * i) for i, v in enumerate(b))) for b in boards)
    cpp = subprocess.run([str(exe), "value", "@test", "big"], input=ints, capture_output=True, text=True, check=True)
    js = JS.replace("4 * 2 ** 24", "16 * 2 ** 24").replace("scale: 1 }", "scale: 1, patterns: 8, stages: 2 }")
    js = js.replace("net.choose(Uint8Array.from(b)).move", "0")
    out = subprocess.run(["node", "-e", js, json.dumps(boards)], capture_output=True, text=True, check=True)
    assert [r[0] for r in json.loads(out.stdout)] == [float(x) for x in cpp.stdout.split()]


def test_downgrade_cpp_and_js_agree_and_keep_legal_moves(tmp_path):
    exe = tmp_path / "ntuple"
    subprocess.run(["g++", "-O2", "-pthread", "-std=c++17", "ntuple/ntuple.cpp", "-o", str(exe)], check=True)
    rnd = random.Random(3)
    boards = [[rnd.choice([0, 1, 2, 3, 7, 9, 11, 12, 13, 14, 15]) for _ in range(16)] for _ in range(200)]
    boards.append([14, 13, 12, 11, 10, 9, 8, 6] + [0] * 8)  # 7 is missing: everything above it drops by one
    ints = "\n".join(str(sum(v << (4 * i) for i, v in enumerate(b))) for b in boards)
    out = subprocess.run([str(exe), "downgrade", "@test", "14"], input=ints, capture_output=True, text=True, check=True)
    cpp = [[int(x) >> (4 * i) & 15 for i in range(16)] for x in out.stdout.split()]
    js = """require('./web/game.js'); require('./web/ntuple.js'); const A = globalThis.AI2048;
    const legal = (b) => A.afterstates(Uint8Array.from(b)).legal.join();
    console.log(JSON.stringify(JSON.parse(process.argv[1]).map((b) => {
      const d = [...A.downgrade(b, 14)]; return [d, legal(b) === legal(d)]; })));"""
    got = json.loads(subprocess.run(["node", "-e", js, json.dumps(boards)], capture_output=True, text=True, check=True).stdout)
    assert [g[0] for g in got] == cpp
    assert all(g[1] for g in got)
    assert cpp[-1][:8] == [13, 12, 11, 10, 9, 8, 7, 6]

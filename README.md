# 2048 + AI

A playable 2048 (single HTML file, works offline) with two AI engines, and a pipeline to train
a strong neural-network player on a GPU (built for Kaggle).

```
python tools/build_web.py            # -> dist/2048.html  (or just open dist/2048.html)
```

## The game

Open `dist/2048.html`. Play with arrows / WASD / swipe, or press **Hint**, **Space** (auto-play), **U** (undo).

| engine | needs training? | strength (measured, headless, same code as the page) |
|---|---|---|
| **Expectimax search** (hand-written heuristic, lookup tables) | no | depth 2: mean score ~65k, 2048 in ~90% of games, 0.1 ms/move; depth 3: ~87k mean, 1.2 ms/move (only 6-10 games each - indicative, not precise) |
| **Neural net** (your `model.json`) | yes | whatever you trained - the page shows the model's own eval stats when loaded |

Drop a `model.json` on the page (or bundle it: `python tools/build_web.py runs/a/model.json`).
Re-measure anything headlessly with `node tools/bench.js search 3 20` or `node tools/bench.js nn model.json 20`.

## The n-tuple network (strongest)

`ntuple/ntuple.cpp`: four 6-cell lookup-table patterns under all 8 symmetries, afterstate TD(0) with
temporal-coherence learning rates, learning each game backwards. A linear model, not a deep net, and
far stronger here: a sandbox run on 4 CPU cores reached mean score ~116k and 2048 in ~98% of games
within 2 minutes (training-game statistics, no look-ahead).

The notebook trains the stronger layout (`train ... big`: 8 patterns, a second set of tables for boards
holding 16384+, ~270 MB in the browser); after 9.5 h it averaged 275,820
without search (1,000 games) and 324,270 with one step of search (100 games, 16384 in 88%), but never
reached 32768. `kaggle_push -Model 32k` trains that run further with endgame practice and tests tile downgrading.

Train it on Kaggle (`notebooks/kaggle_ntuple.ipynb`, CPU) with `tools\kaggle_push.ps1`, download the
output, then load `ntuple_model.bin.gz` in the page.

## Neural net taught by the n-tuple network (GPU)

`ai2048/distill.py` copies the n-tuple network's move ranking and values into the neural net, then
`ai2048.train --init` fine-tunes it by self-play. `tools\\kaggle_push.ps1` runs the whole thing
(`notebooks/kaggle_distill.ipynb`, ~10 GPU hours). Only smoke-tested so far.

## The neural net

**Afterstate value network, trained by batched TD learning, no teacher.**

* `V(afterstate)` = expected future score, where the *afterstate* is the board right after your
  move and before the random tile. A move is chosen by `argmax reward/scale + gamma * V(afterstate)`.
* Net: one-hot tile exponents -> 3x3 ResNet (no BatchNorm, zero-init residual branches) -> MLP -> scalar.
  Default 64ch x 3 blocks (0.5M params); the notebook uses 128ch x 4 blocks.
* Training (`ai2048/train.py`): thousands of games advance in lock-step on the GPU (the rules are
  65k-entry lookup tables applied with gathers, `ai2048/game.py`). Transitions go in a replay buffer;
  targets are 10-step returns (`--nstep`) bootstrapped from a slow EMA copy of the net, which also plays the games. Samples are randomly
  rotated/flipped (8x data). Time-budgeted cosine LR, fp16 on CUDA, resumable checkpoints, and the
  best periodic eval is kept as `best_model.json` because TD can wobble.
* Inference: 1-ply greedy in the browser; in Python `--lookahead` adds a 2-ply expectimax over the net, and `--rollout-depth 20`
  looks 20 moves ahead by sampling (GPU; the browser page does not do this).

### Train on Kaggle

1. Upload `notebooks/kaggle_train.ipynb` (File -> Import), set **Accelerator = GPU** and **Internet = On**.
2. Run the speed-check cell, then do a ~1 hour pilot (`HOURS = 1`) and read the `EVAL` lines. Scores
   should climb over the first hour; if not, stop and tell me - don't burn the full budget.
3. Set `HOURS` (up to ~10 per session) and Save & Run All. Output: `model.json`, `best_model.json`,
   `metrics.json`, `last.pt`, and `2048.html` with the net bundled.

Or start it from your own machine with `tools/kaggle_push.sh` (Linux/macOS) or `tools\kaggle_push.ps1` (PowerShell).
Both need `pip install kaggle` and a one-time `kaggle auth login`.

Locally (any machine with torch): `python -m ai2048.train --out runs/a --hours 1` then
`python -m ai2048.evaluate runs/a/model.json --games 200 [--lookahead]`.

### Honest status

I developed this on a CPU-only sandbox with no GPU. The pipeline is tested (rules vs a reference,
Python-vs-JS parity for rules/net/slide animation, training smoke + resume, lookahead vs brute force),
and a 10-minute CPU run with a tiny net climbed from ~1.6k to ~7.5k greedy mean score, with 2-ply
lookahead roughly doubling that - but **no full-scale GPU run has been done**, so I can't promise the
net reaches 2048 reliably, or beats the expectimax engine, until you run the pilot. Knobs if it stalls:
`--gamma 0.995`, lower `--lr`, wider net, more `--updates-per-step`.
A small CPU-trained demo was observed to dip after peaking early, which is why `best_model.json` exists.

## Layout

```
ai2048/game.py      batched rules on torch (table lookups), symmetries, reference implementation
ai2048/model.py     net + model.json export/import
ai2048/agent.py     greedy / symmetry-averaged / 2-ply lookahead play
ai2048/train.py     TD trainer (CLI)       ai2048/evaluate.py   evaluation (CLI)
web/                game.js (rules) search.js (expectimax) nn.js (inference) app.js + index.html + style.css
tools/build_web.py  bundle into dist/2048.html     tools/bench.js  headless engine benchmark
notebooks/          Kaggle training notebook
tests/              python -m pytest tests -q   (JS parity tests need node)
```

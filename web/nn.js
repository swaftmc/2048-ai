/* Inference for the afterstate value network (ai2048/model.py) in plain JavaScript.
 * Activations are stored channel-last ([cell][channel]) so every inner loop is contiguous.
 */
(function (root) {
  'use strict';
  const A = (root.AI2048 = root.AI2048 || {});

  function decode(t) {
    const bin = atob(t.data), u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer);
  }

  // conv weight [out][in][ky][kx] -> [out][ky][kx][in]
  function reorderConv(w, O, I) {
    const r = new Float32Array(w.length);
    for (let o = 0; o < O; o++) for (let i = 0; i < I; i++) for (let k = 0; k < 9; k++) r[(o * 9 + k) * I + i] = w[(o * I + i) * 9 + k];
    return r;
  }

  const NB = []; // NB[cell] = list of [kernelIndex, neighbourCell]
  for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) {
    const l = [];
    for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
      const yy = y + ky - 1, xx = x + kx - 1;
      if (yy >= 0 && yy < 4 && xx >= 0 && xx < 4) l.push([ky * 3 + kx, yy * 4 + xx]);
    }
    NB.push(l);
  }

  class Net {
    constructor(doc) {
      if (doc.format !== '2048-afterstate-net') throw new Error('not a 2048 afterstate net file');
      const { width: W, blocks: nb, hidden: H } = doc.arch;
      this.W = W; this.H = H; this.rewardScale = doc.reward_scale; this.gamma = doc.gamma === undefined ? 1 : doc.gamma; this.meta = doc.meta || {};
      const t = {};
      for (const k in doc.tensors) t[k] = decode(doc.tensors[k]);
      this.stem = { w: reorderConv(t['stem.weight'], W, 16), b: t['stem.bias'] };
      this.blocks = [];
      for (let i = 0; i < nb; i++) {
        this.blocks.push({
          w1: reorderConv(t[`blocks.${i}.c1.weight`], W, W), b1: t[`blocks.${i}.c1.bias`],
          w2: reorderConv(t[`blocks.${i}.c2.weight`], W, W), b2: t[`blocks.${i}.c2.bias`],
        });
      }
      // torch flattens [channel][cell]; we hold [cell][channel]
      const f1 = t['fc1.weight'], r1 = new Float32Array(f1.length);
      for (let h = 0; h < H; h++) for (let c = 0; c < W; c++) for (let cell = 0; cell < 16; cell++) r1[h * W * 16 + cell * W + c] = f1[h * W * 16 + c * 16 + cell];
      this.fc1 = { w: r1, b: t['fc1.bias'] };
      this.fc2 = { w: t['fc2.weight'], b: t['fc2.bias'][0] };
      this.x = new Float32Array(16 * W); this.y = new Float32Array(16 * W); this.z = new Float32Array(16 * W);
    }

    /** out = conv3x3(relu?(inp)) + bias  (+ residual added by the caller) */
    _conv(inp, w, b, out, reluIn) {
      const W = this.W;
      for (let cell = 0; cell < 16; cell++) {
        const nb = NB[cell], base = cell * W;
        for (let o = 0; o < W; o++) {
          let s = b[o];
          for (let n = 0; n < nb.length; n++) {
            const wo = (o * 9 + nb[n][0]) * W, io = nb[n][1] * W;
            if (reluIn) for (let i = 0; i < W; i++) { const v = inp[io + i]; if (v > 0) s += w[wo + i] * v; }
            else for (let i = 0; i < W; i++) s += w[wo + i] * inp[io + i];
          }
          out[base + o] = s;
        }
      }
    }

    /** V(afterstate) for one board (Uint8Array(16) of exponents). */
    value(board) {
      const W = this.W, x = this.x, y = this.y, z = this.z;
      // stem on a one-hot input: just pick the weight column of each neighbour's exponent
      for (let cell = 0; cell < 16; cell++) {
        const nb = NB[cell];
        for (let o = 0; o < W; o++) {
          let s = this.stem.b[o];
          for (let n = 0; n < nb.length; n++) s += this.stem.w[(o * 9 + nb[n][0]) * 16 + board[nb[n][1]]];
          x[cell * W + o] = s;
        }
      }
      for (const blk of this.blocks) {
        this._conv(x, blk.w1, blk.b1, y, true);
        this._conv(y, blk.w2, blk.b2, z, true);
        for (let i = 0; i < 16 * W; i++) x[i] += z[i];
      }
      const H = this.H, n = 16 * W;
      let out = this.fc2.b;
      for (let h = 0; h < H; h++) {
        let s = this.fc1.b[h];
        const wo = h * n;
        for (let i = 0; i < n; i++) { const v = x[i]; if (v > 0) s += this.fc1.w[wo + i] * v; }
        if (s > 0) out += this.fc2.w[h] * s;
      }
      return out;
    }

    /** Greedy move: argmax reward/scale + V(afterstate). Returns {move, values}. */
    choose(board) {
      const { after, reward, legal } = A.afterstates(board);
      const values = [-Infinity, -Infinity, -Infinity, -Infinity];
      let move = -1, best = -Infinity;
      for (let d = 0; d < 4; d++) {
        if (!legal[d]) continue;
        const q = reward[d] / this.rewardScale + this.gamma * this.value(after[d]);
        values[d] = q;
        if (q > best) { best = q; move = d; }
      }
      return { move, values };
    }
  }

  A.NN = { Net };
})(typeof globalThis !== 'undefined' ? globalThis : window);

/* Inference for the n-tuple network (ntuple/ntuple.cpp): V(afterstate) is a sum of table lookups,
 * 4 six-cell patterns under all 8 board symmetries. Moves use a one-spawn expectimax over V.
 */
(function (root) {
  'use strict';
  const A = (root.AI2048 = root.AI2048 || {});
  const LAYOUTS = {
    4: [[0, 1, 2, 3, 4, 5], [4, 5, 6, 7, 8, 9], [0, 1, 2, 4, 5, 6], [4, 5, 6, 8, 9, 10]],
    8: [[0, 1, 2, 4, 5, 6], [1, 2, 5, 6, 9, 13], [0, 1, 2, 3, 4, 5], [0, 1, 5, 6, 7, 10],
      [0, 1, 2, 5, 9, 10], [0, 1, 5, 9, 13, 14], [0, 1, 5, 8, 9, 13], [0, 1, 2, 4, 6, 10]],
  };
  const TABLE = 1 << 24;

  function features(patterns) { // [table offset, six cell indices]
    const syms = [], out = [];
    for (let flip = 0; flip < 2; flip++) {
      for (let rot = 0; rot < 4; rot++) {
        let g = [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((c) => r * 4 + (flip ? 3 - c : c)));
        for (let k = 0; k < rot; k++) g = g.map((row, r) => row.map((_, c) => g[c][3 - r]));
        syms.push(g.flat());
      }
    }
    patterns.forEach((p, i) => syms.forEach((s) => out.push([i * TABLE, ...p.map((cell) => s[cell])])));
    return out;
  }

  /** Twin of downgrade() in ntuple.cpp: halve the tiles above the largest missing one. */
  function downgrade(board, limit) {
    const b = Uint8Array.from(board);
    while (limit > 0) {
      const max = Math.max(...b);
      if (max < limit) break;
      let gap = max - 1;
      while (gap > 0 && b.includes(gap)) gap--;
      if (gap === 0) break;
      for (let i = 0; i < 16; i++) if (b[i] > gap) b[i]--;
    }
    return b;
  }

  class NTuple {
    constructor(header, weights) {
      if (header.format !== '2048-ntuple') throw new Error('not a 2048 n-tuple file');
      const n = header.patterns || 4;
      this.stages = header.stages || 1;
      if (!LAYOUTS[n] || weights.length !== this.stages * n * TABLE) throw new Error('n-tuple file is truncated');
      this.features = features(LAYOUTS[n]); this.stageSize = n * TABLE;
      this.w = weights; this.scale = header.scale; this.meta = header.meta || {};
    }

    /** Parse the decompressed bytes written by tools/export_ntuple.py. */
    static parse(buffer) {
      const bytes = new Uint8Array(buffer), end = bytes.indexOf(10);
      const header = JSON.parse(new TextDecoder().decode(bytes.subarray(0, end)));
      return new NTuple(header, new Int16Array(buffer, end + 1));
    }

    value(b) {
      const w = this.w, fs = this.features;
      let base = 0;
      if (this.stages > 1) for (let i = 0; i < 16; i++) if (b[i] >= 14) { base = this.stageSize; break; }
      let v = 0;
      for (let k = 0; k < fs.length; k++) {
        const f = fs[k];
        v += w[base + f[0] + (b[f[1]] | (b[f[2]] << 4) | (b[f[3]] << 8) | (b[f[4]] << 12) | (b[f[5]] << 16) | (b[f[6]] << 20))];
      }
      return v * this.scale;
    }

    /** Average over every spawn of the best follow-up move's reward + V. */
    expect(after, depth = 1) {
      const b = after.slice();
      let total = 0, n = 0;
      for (let i = 0; i < 16; i++) {
        if (after[i]) continue;
        n++;
        for (let tile = 1; tile <= 2; tile++) {
          b[i] = tile;
          let best = -Infinity;
          for (let d = 0; d < 4; d++) {
            const m = A.move(b, d);
            if (m.moved) best = Math.max(best, m.reward + (depth > 1 ? this.expect(m.board, depth - 1) : this.value(m.board)));
          }
          total += (tile === 1 ? 0.9 : 0.1) * (best === -Infinity ? 0 : best);
        }
        b[i] = 0;
      }
      return n ? total / n : this.value(after);
    }

    choose(board, depth = 1) {
      board = downgrade(board, this.meta.downgrade || 0); // same legal moves, more familiar tiles
      const values = [-Infinity, -Infinity, -Infinity, -Infinity];
      let move = -1, best = -Infinity;
      for (let d = 0; d < 4; d++) {
        const m = A.move(board, d);
        if (!m.moved) continue;
        const q = m.reward + (depth ? this.expect(m.board, depth) : this.value(m.board));
        values[d] = q;
        if (q > best) { best = q; move = d; }
      }
      return { move, values };
    }
  }

  A.NTuple = NTuple; A.downgrade = downgrade;
})(typeof globalThis !== 'undefined' ? globalThis : window);

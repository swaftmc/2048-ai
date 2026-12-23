/* Inference for the n-tuple network (ntuple/ntuple.cpp): V(afterstate) is a sum of table lookups,
 * 4 six-cell patterns under all 8 board symmetries. Moves use a one-spawn expectimax over V.
 */
(function (root) {
  'use strict';
  const A = (root.AI2048 = root.AI2048 || {});
  const PATTERNS = [[0, 1, 2, 3, 4, 5], [4, 5, 6, 7, 8, 9], [0, 1, 2, 4, 5, 6], [4, 5, 6, 8, 9, 10]];
  const TABLE = 1 << 24;

  const FEATURES = []; // [table offset, six cell indices]
  (function build() {
    const syms = [];
    for (let flip = 0; flip < 2; flip++) {
      for (let rot = 0; rot < 4; rot++) {
        let g = [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((c) => r * 4 + (flip ? 3 - c : c)));
        for (let k = 0; k < rot; k++) g = g.map((row, r) => row.map((_, c) => g[c][3 - r]));
        syms.push(g.flat());
      }
    }
    PATTERNS.forEach((p, i) => syms.forEach((s) => FEATURES.push([i * TABLE, ...p.map((cell) => s[cell])])));
  })();

  class NTuple {
    constructor(header, weights) {
      if (header.format !== '2048-ntuple') throw new Error('not a 2048 n-tuple file');
      if (weights.length !== PATTERNS.length * TABLE) throw new Error('n-tuple file is truncated');
      this.w = weights; this.scale = header.scale; this.meta = header.meta || {};
    }

    /** Parse the decompressed bytes written by tools/export_ntuple.py. */
    static parse(buffer) {
      const bytes = new Uint8Array(buffer), end = bytes.indexOf(10);
      const header = JSON.parse(new TextDecoder().decode(bytes.subarray(0, end)));
      return new NTuple(header, new Int16Array(buffer, end + 1));
    }

    value(b) {
      const w = this.w;
      let v = 0;
      for (let k = 0; k < FEATURES.length; k++) {
        const f = FEATURES[k];
        v += w[f[0] + (b[f[1]] | (b[f[2]] << 4) | (b[f[3]] << 8) | (b[f[4]] << 12) | (b[f[5]] << 16) | (b[f[6]] << 20))];
      }
      return v * this.scale;
    }

    /** Average over every spawn of the best follow-up move's reward + V. */
    expect(after) {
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
            if (m.moved) best = Math.max(best, m.reward + this.value(m.board));
          }
          total += (tile === 1 ? 0.9 : 0.1) * (best === -Infinity ? 0 : best);
        }
        b[i] = 0;
      }
      return n ? total / n : this.value(after);
    }

    choose(board, depth = 1) {
      const values = [-Infinity, -Infinity, -Infinity, -Infinity];
      let move = -1, best = -Infinity;
      for (let d = 0; d < 4; d++) {
        const m = A.move(board, d);
        if (!m.moved) continue;
        const q = m.reward + (depth ? this.expect(m.board) : this.value(m.board));
        values[d] = q;
        if (q > best) { best = q; move = d; }
      }
      return { move, values };
    }
  }

  A.NTuple = NTuple;
})(typeof globalThis !== 'undefined' ? globalThis : window);

/* Expectimax with a hand-written heuristic - the engine that plays well with no training at all.
 * Rows are packed 16-bit codes; the heuristic of a row is one table lookup. Values are
 * "higher is better" scores, only their ordering across the four moves matters.
 */
(function (root) {
  'use strict';
  const A = (root.AI2048 = root.AI2048 || {});
  const { NEXT } = A;

  // Row heuristic (the widely used monotonicity / merges / empties blend).
  const H = new Float64Array(65536);
  (function build() {
    const LOST = 200000, MONO_W = 47, SUM_W = 11, MERGE_W = 700, EMPTY_W = 270;
    for (let code = 0; code < 65536; code++) {
      const line = [code & 15, (code >> 4) & 15, (code >> 8) & 15, (code >> 12) & 15];
      let sum = 0, empty = 0, merges = 0, prev = 0, counter = 0;
      for (let i = 0; i < 4; i++) {
        const rank = line[i];
        sum += Math.pow(rank, 3.5);
        if (rank === 0) empty++;
        else {
          if (prev === rank) counter++;
          else if (counter > 0) { merges += 1 + counter; counter = 0; }
          prev = rank;
        }
      }
      if (counter > 0) merges += 1 + counter;
      let monoL = 0, monoR = 0;
      for (let i = 1; i < 4; i++) {
        const a = Math.pow(line[i - 1], 4), b = Math.pow(line[i], 4);
        if (line[i - 1] > line[i]) monoL += a - b; else monoR += b - a;
      }
      H[code] = LOST + EMPTY_W * empty + MERGE_W * merges - MONO_W * Math.min(monoL, monoR) - SUM_W * sum;
    }
  })();

  const tmpA = new Int32Array(4), tmpB = new Int32Array(4);
  function transpose(r, o) {
    for (let c = 0; c < 4; c++) {
      const s = 4 * c;
      o[c] = ((r[0] >> s) & 15) | (((r[1] >> s) & 15) << 4) | (((r[2] >> s) & 15) << 8) | (((r[3] >> s) & 15) << 12);
    }
  }
  function exec(r, d, out) {
    if (d < 2) {
      const T = NEXT[d];
      out[0] = T[r[0]]; out[1] = T[r[1]]; out[2] = T[r[2]]; out[3] = T[r[3]];
    } else {
      const T = NEXT[d - 2];
      transpose(r, tmpA);
      tmpB[0] = T[tmpA[0]]; tmpB[1] = T[tmpA[1]]; tmpB[2] = T[tmpA[2]]; tmpB[3] = T[tmpA[3]];
      transpose(tmpB, out);
    }
  }
  function heur(r) {
    transpose(r, tmpA);
    return H[r[0]] + H[r[1]] + H[r[2]] + H[r[3]] + H[tmpA[0]] + H[tmpA[1]] + H[tmpA[2]] + H[tmpA[3]];
  }

  // direct-mapped transposition table
  const CBITS = 20, CMASK = (1 << CBITS) - 1;
  const ckA = new Int32Array(1 << CBITS), ckB = new Int32Array(1 << CBITS);
  const cDepth = new Int8Array(1 << CBITS).fill(-1), cVal = new Float64Array(1 << CBITS);
  const POOL = Array.from({ length: 24 }, () => new Int32Array(4));
  let nodes = 0;

  function maxNode(r, depth, ply) {
    let best = 0;
    const out = POOL[ply];
    for (let d = 0; d < 4; d++) {
      exec(r, d, out);
      if (out[0] === r[0] && out[1] === r[1] && out[2] === r[2] && out[3] === r[3]) continue;
      const v = chance(out, depth, ply + 1);
      if (v > best) best = v;
    }
    return best;
  }

  function chance(r, depth, ply) {
    if (depth <= 0) return heur(r);
    nodes++;
    const ka = r[0] | (r[1] << 16), kb = r[2] | (r[3] << 16);
    const h = (Math.imul(ka, 0x9e3779b1) ^ Math.imul(kb, 0x85ebca6b)) >>> 12 & CMASK;
    if (cDepth[h] === depth && ckA[h] === ka && ckB[h] === kb) return cVal[h];
    let sum = 0, n = 0;
    for (let row = 0; row < 4; row++) {
      const code = r[row];
      for (let col = 0; col < 4; col++) {
        if ((code >> (4 * col)) & 15) continue;
        n++;
        r[row] = code | (1 << (4 * col));
        sum += 0.9 * maxNode(r, depth - 1, ply);
        r[row] = code | (2 << (4 * col));
        sum += 0.1 * maxNode(r, depth - 1, ply);
        r[row] = code;
      }
    }
    const v = n ? sum / n : 0;
    cDepth[h] = depth; ckA[h] = ka; ckB[h] = kb; cVal[h] = v;
    return v;
  }

  /** Depth = how many spawn+move rounds to look past the first move. 0 = greedy on the heuristic. */
  function choose(board, depth) {
    const rows = new Int32Array([0, 1, 2, 3].map((r) => board[r * 4] | (board[r * 4 + 1] << 4) | (board[r * 4 + 2] << 8) | (board[r * 4 + 3] << 12)));
    const values = [-Infinity, -Infinity, -Infinity, -Infinity], out = new Int32Array(4);
    nodes = 0;
    let move = -1, best = -Infinity;
    for (let d = 0; d < 4; d++) {
      exec(rows, d, out);
      if (out[0] === rows[0] && out[1] === rows[1] && out[2] === rows[2] && out[3] === rows[3]) continue;
      const after = Int32Array.from(out);
      const v = chance(after, depth, 1);
      values[d] = v;
      if (v > best) { best = v; move = d; }
    }
    return { move, values, nodes };
  }

  /** Depth that keeps a move fast early on and thorough when the board is tight. */
  function autoDepth(board) {
    let empty = 0;
    for (let i = 0; i < 16; i++) if (!board[i]) empty++;
    return empty >= 7 ? 2 : empty >= 4 ? 3 : 4;
  }

  A.search = { choose, autoDepth };
})(typeof globalThis !== 'undefined' ? globalThis : window);

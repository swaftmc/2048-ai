/* 2048 rules - the JS twin of ai2048/game.py (tests/test_web.py checks they agree).
 *
 * Board: Uint8Array(16), row-major, each cell the tile EXPONENT (0 empty, 1 = 2, 11 = 2048).
 * Moves: 0 left, 1 right, 2 up, 3 down. A row packs into a 16-bit code (cell 0 = low nibble)
 * and a 65,536-entry table gives the slid row and its score, exactly like the Python side.
 */
(function (root) {
  'use strict';
  const A = (root.AI2048 = root.AI2048 || {});
  const LEFT = 0, RIGHT = 1, UP = 2, DOWN = 3, MAX_EXP = 15;

  const NEXT = [new Uint16Array(65536), new Uint16Array(65536)]; // [left, right]
  const REW = [new Float32Array(65536), new Float32Array(65536)];

  (function build() {
    const up = (v) => Math.min(v + 1, MAX_EXP);
    for (let code = 0; code < 65536; code++) {
      const e = [code & 15, (code >> 4) & 15, (code >> 8) & 15, (code >> 12) & 15];
      const x = e.filter((v) => v), pad = 4 - x.length;
      for (let i = 0; i < pad; i++) x.push(0);
      const [x0, x1, x2, x3] = x;
      const m01 = x0 === x1 && x0 !== 0;
      const m12 = x1 === x2 && x1 !== 0 && !m01;
      const m23 = x2 === x3 && x2 !== 0 && !m12;
      const o0 = m01 ? up(x0) : x0;
      const o1 = m01 ? (m23 ? up(x2) : x2) : m12 ? up(x1) : x1;
      const o2 = m01 ? (m23 ? 0 : x3) : m12 ? x3 : m23 ? up(x2) : x2;
      const o3 = m01 || m12 || m23 ? 0 : x3;
      const r = (m01 ? 2 ** (x0 + 1) : 0) + (m12 ? 2 ** (x1 + 1) : 0) + (m23 ? 2 ** (x2 + 1) : 0);
      NEXT[0][code] = o0 | (o1 << 4) | (o2 << 8) | (o3 << 12);
      REW[0][code] = r;
    }
    // right = reverse(left(reverse(row)))
    for (let code = 0; code < 65536; code++) {
      const rev = ((code & 15) << 12) | (((code >> 4) & 15) << 8) | (((code >> 8) & 15) << 4) | (code >> 12);
      const l = NEXT[0][rev];
      NEXT[1][code] = ((l & 15) << 12) | (((l >> 4) & 15) << 8) | (((l >> 8) & 15) << 4) | (l >> 12);
      REW[1][code] = REW[0][rev];
    }
  })();

  const rowCode = (b, r) => b[r * 4] | (b[r * 4 + 1] << 4) | (b[r * 4 + 2] << 8) | (b[r * 4 + 3] << 12);
  const colCode = (b, c) => b[c] | (b[4 + c] << 4) | (b[8 + c] << 8) | (b[12 + c] << 12);

  /** Slide the board. Returns {board, reward, moved}. Does not spawn. */
  function move(board, d) {
    const out = new Uint8Array(16);
    let reward = 0;
    const side = d & 1, T = NEXT[side], R = REW[side];
    for (let i = 0; i < 4; i++) {
      const code = d < UP ? rowCode(board, i) : colCode(board, i);
      const n = T[code];
      reward += R[code];
      for (let j = 0; j < 4; j++) {
        const v = (n >> (4 * j)) & 15;
        if (d < UP) out[i * 4 + j] = v; else out[j * 4 + i] = v;
      }
    }
    let moved = false;
    for (let i = 0; i < 16; i++) if (out[i] !== board[i]) { moved = true; break; }
    return { board: out, reward, moved };
  }

  /** All four moves: {after:[4 boards], reward:[4], legal:[4]}. */
  function afterstates(board) {
    const after = [], reward = [], legal = [];
    for (let d = 0; d < 4; d++) {
      const m = move(board, d);
      after.push(m.board); reward.push(m.reward); legal.push(m.moved);
    }
    return { after, reward, legal };
  }

  const emptyCells = (b) => { const o = []; for (let i = 0; i < 16; i++) if (!b[i]) o.push(i); return o; };

  /** Drop a tile (90% 2 / 10% 4) on a random empty cell. Returns {board, cell, exp} (cell -1 if full). */
  function spawn(board, rng) {
    rng = rng || Math.random;
    const e = emptyCells(board);
    if (!e.length) return { board, cell: -1, exp: 0 };
    const cell = e[Math.floor(rng() * e.length)], exp = rng() < 0.1 ? 2 : 1;
    const out = board.slice(); out[cell] = exp;
    return { board: out, cell, exp };
  }

  const newBoard = (rng) => spawn(spawn(new Uint8Array(16), rng).board, rng).board;
  const isDead = (board) => { for (let d = 0; d < 4; d++) if (move(board, d).moved) return false; return true; };
  const maxExp = (b) => { let m = 0; for (let i = 0; i < 16; i++) if (b[i] > m) m = b[i]; return m; };

  // ---- tile-level slide, for animation. Mirrors move() but keeps tile identity.
  const LINES = [
    [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((c) => r * 4 + c)),
    [0, 1, 2, 3].map((r) => [3, 2, 1, 0].map((c) => r * 4 + c)),
    [0, 1, 2, 3].map((c) => [0, 1, 2, 3].map((r) => r * 4 + c)),
    [0, 1, 2, 3].map((c) => [3, 2, 1, 0].map((r) => r * 4 + c)),
  ];
  let nextId = 1;
  /** grid: array(16) of {id, e} | null. Returns {grid, merges:[[a,b,merged]], reward, moved}. */
  function slideTiles(grid, d) {
    const out = new Array(16).fill(null), merges = [];
    let reward = 0;
    for (const line of LINES[d]) {
      const tiles = line.map((i) => grid[i]).filter(Boolean);
      let k = 0;
      for (let i = 0; i < tiles.length; i++, k++) {
        const t = tiles[i], n = tiles[i + 1];
        if (n && n.e === t.e) {
          const m = { id: nextId++, e: Math.min(t.e + 1, MAX_EXP) };
          out[line[k]] = m; merges.push([t, n, m]); reward += 2 ** (t.e + 1); i++;
        } else out[line[k]] = t;
      }
    }
    let moved = false;
    for (let i = 0; i < 16; i++) if (out[i] !== grid[i]) moved = true;
    return { grid: out, merges, reward, moved };
  }
  const makeTile = (e) => ({ id: nextId++, e });

  Object.assign(A, {
    LEFT, RIGHT, UP, DOWN, MAX_EXP, NEXT, REW, move, afterstates, spawn, newBoard, isDead,
    maxExp, emptyCells, slideTiles, makeTile, DIR_NAMES: ['left', 'right', 'up', 'down'],
  });
})(typeof globalThis !== 'undefined' ? globalThis : window);

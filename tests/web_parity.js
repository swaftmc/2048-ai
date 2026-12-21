// Run by tests/test_web.py: evaluates the browser code on vectors produced by Python.
const fs = require('fs');
require('../web/game.js'); require('../web/search.js'); require('../web/nn.js');
const A = globalThis.AI2048;
const v = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = { moves: [], values: [], slide: [], search: [] };
for (const b of v.boards) {
  const { after, reward, legal } = A.afterstates(Uint8Array.from(b));
  out.moves.push({ after: after.map((x) => Array.from(x)), reward, legal });
  // tile-level slide must agree with the table move
  const grid = Array.from(b).map((e) => (e ? A.makeTile(e) : null));
  out.slide.push([0, 1, 2, 3].map((d) => {
    const s = A.slideTiles(grid, d);
    return { board: s.grid.map((t) => (t ? t.e : 0)), reward: s.reward, moved: s.moved };
  }));
}
if (v.net) {
  const net = new A.NN.Net(v.net);
  for (const b of v.boards) out.values.push(net.value(Uint8Array.from(b)));
}
for (const b of v.boards.slice(0, 20)) {
  const r = A.search.choose(Uint8Array.from(b), 1);
  out.search.push({ move: r.move, legal: A.afterstates(Uint8Array.from(b)).legal });
}
console.log(JSON.stringify(out));

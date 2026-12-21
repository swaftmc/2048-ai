// Play headless games with the exact browser code and report how strong an engine is.
//   node tools/bench.js search 3 20          # expectimax, depth 3, 20 games
//   node tools/bench.js nn runs/a/model.json 20
require('../web/game.js'); require('../web/search.js'); require('../web/nn.js');
const fs = require('fs');
const A = globalThis.AI2048;
const [kind, arg, gamesArg] = process.argv.slice(2);
const games = +(kind === 'nn' ? gamesArg : gamesArg) || 10;
let pick;
if (kind === 'nn') { const net = new A.NN.Net(JSON.parse(fs.readFileSync(arg, 'utf8'))); pick = (b) => net.choose(b).move; }
else { const d = arg === 'auto' ? null : +arg; pick = (b) => A.search.choose(b, d === null ? A.search.autoDepth(b) : d).move; }
const scores = [], tiles = [], t0 = Date.now(); let nm = 0;
for (let g = 0; g < games; g++) {
  let b = A.newBoard(), s = 0;
  for (;;) {
    const m = pick(b); if (m < 0) break;
    const r = A.move(b, m); s += r.reward; b = A.spawn(r.board).board; nm++;
  }
  scores.push(s); tiles.push(A.maxExp(b));
  process.stderr.write(`game ${g + 1}/${games}: score ${s} tile ${2 ** A.maxExp(b)}\n`);
}
const reach = (e) => (100 * tiles.filter((t) => t >= e).length / games).toFixed(0) + '%';
console.log(JSON.stringify({ games, mean_score: Math.round(scores.reduce((a, b) => a + b) / games),
  reach: { 1024: reach(10), 2048: reach(11), 4096: reach(12), 8192: reach(13) },
  ms_per_move: +((Date.now() - t0) / nm).toFixed(2) }));

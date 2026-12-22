/* UI: play yourself, ask for a hint, or let an engine play. */
(function () {
  'use strict';
  const A = window.AI2048;
  const $ = (id) => document.getElementById(id);
  const ARROWS = ['←', '→', '↑', '↓'];
  const COLORS = ['#cdc1b4', '#eee4da', '#ede0c8', '#f2b179', '#f59563', '#f67c5f', '#f65e3b', '#edcf72', '#edcc61', '#edc850', '#edc53f', '#edc22e', '#3c3a32', '#3c3a32', '#2b2a24', '#1d1c17'];
  const boardEl = $('board');
  let grid = new Array(16).fill(null), els = new Map();
  let score = 0, moves = 0, best = +localStorage.getItem('2048best') || 0, history = [];
  let over = false, wonShown = false, auto = false, timer = null, net = null, locked = false;

  // ---------------------------------------------------------------- layout
  const GAP = 2.4;
  const size = (100 - 5 * GAP) / 4;
  function place(el, cell) {
    el.style.left = GAP + (cell % 4) * (size + GAP) + '%';
    el.style.top = GAP + Math.floor(cell / 4) * (size + GAP) + '%';
  }
  for (let i = 0; i < 16; i++) { const c = document.createElement('div'); c.className = 'cell'; place(c, i); boardEl.appendChild(c); }

  function makeEl(tile, cell, cls) {
    const el = document.createElement('div');
    el.className = 'tile ' + (cls || '');
    const v = 2 ** tile.e;
    el.textContent = v;
    el.style.background = COLORS[Math.min(tile.e, 15)];
    el.style.color = tile.e <= 2 ? '#776e65' : '#f9f6f2';
    el.style.fontSize = (v < 100 ? 0.075 : v < 1000 ? 0.062 : v < 10000 ? 0.05 : 0.04) * boardEl.clientWidth + 'px';
    place(el, cell);
    boardEl.appendChild(el);
    els.set(tile.id, el);
    return el;
  }
  const boardOf = () => Uint8Array.from(grid, (t) => (t ? t.e : 0));
  function rebuild(exps) {
    for (const el of els.values()) el.remove();
    els.clear();
    grid = Array.from(exps, (e) => (e ? A.makeTile(e) : null));
    grid.forEach((t, i) => t && makeEl(t, i));
  }

  // ---------------------------------------------------------------- game
  function setScore() {
    $('score').textContent = score; $('best').textContent = best;
    $('s-moves').textContent = moves;
    $('s-tile').textContent = 2 ** A.maxExp(boardOf());
  }
  function save() {
    localStorage.setItem('2048best', best);
    localStorage.setItem('2048game', JSON.stringify({ b: Array.from(boardOf()), score, moves, over }));
  }
  function newGame(exps) {
    stopAuto();
    over = false; wonShown = false; history = []; score = 0; moves = 0;
    $('overlay').classList.remove('show');
    rebuild(exps || A.newBoard());
    showValues(null); setScore(); save(); updateButtons();
  }
  function doMove(d) {
    if (over) return false;
    const s = A.slideTiles(grid, d);
    if (!s.moved) return false;
    history.push({ b: Array.from(boardOf()), score, moves });
    if (history.length > 500) history.shift();
    const dest = new Map();
    s.grid.forEach((t, i) => t && dest.set(t.id, i));
    for (const [a, b, m] of s.merges) {
      const cell = s.grid.indexOf(m);
      for (const t of [a, b]) { place(els.get(t.id), cell); const el = els.get(t.id); setTimeout(() => { el.remove(); }, 110); els.delete(t.id); }
    }
    for (const t of s.grid) if (t && els.has(t.id)) place(els.get(t.id), s.grid.indexOf(t));
    grid = s.grid;
    for (const [, , m] of s.merges) makeEl(m, grid.indexOf(m), 'merged');
    const sp = A.spawn(boardOf());
    if (sp.cell >= 0) { const t = A.makeTile(sp.exp); grid[sp.cell] = t; makeEl(t, sp.cell, 'new'); }
    score += s.reward; moves++;
    if (score > best) best = score;
    if (!wonShown && A.maxExp(boardOf()) >= 11) { wonShown = true; flash('2048!'); }
    if (A.isDead(boardOf())) endGame();
    setScore(); save(); updateButtons();
    return true;
  }
  function flash(text) {
    const o = $('overlay'); $('overlay-text').textContent = text; $('again').style.display = 'none';
    o.classList.add('show'); setTimeout(() => { if (!over) o.classList.remove('show'); }, 1100);
  }
  function endGame() {
    over = true; stopAuto();
    $('overlay-text').textContent = 'Game over · ' + score; $('again').style.display = '';
    $('overlay').classList.add('show');
  }
  function undo() {
    const h = history.pop(); if (!h) return;
    stopAuto(); over = false; $('overlay').classList.remove('show');
    score = h.score; moves = h.moves; rebuild(h.b); showValues(null); setScore(); save(); updateButtons();
  }

  // ---------------------------------------------------------------- engines
  const engine = () => $('engine').value;
  function depthFor(b) { const v = $('depth').value; return v === 'auto' ? A.search.autoDepth(b) : +v; }
  function think() {
    const b = boardOf(), t0 = performance.now();
    let r, detail;
    if (engine() === 'nn' && net) { r = net.choose(b); detail = 'net'; }
    else { const d = depthFor(b); r = A.search.choose(b, d); detail = `depth ${d} · ${r.nodes.toLocaleString()} nodes`; }
    $('s-think').textContent = (performance.now() - t0).toFixed(0) + ' ms';
    $('s-detail').textContent = detail;
    return r;
  }
  function showValues(r) {
    const chips = document.querySelectorAll('.mv');
    const vals = r ? r.values : [-Infinity, -Infinity, -Infinity, -Infinity];
    const live = vals.filter(Number.isFinite), lo = Math.min(...live), hi = Math.max(...live);
    chips.forEach((c, d) => {
      const ok = Number.isFinite(vals[d]);
      c.classList.toggle('illegal', r && !ok);
      c.classList.toggle('best', !!r && d === r.move);
      c.querySelector('.fill').style.height = r && ok ? (hi > lo ? 12 + 88 * (vals[d] - lo) / (hi - lo) : 60) + '%' : '0';
      c.querySelector('.n').textContent = r && ok ? (engine() === 'nn' ? vals[d].toFixed(2) : (vals[d] / 1000).toFixed(0) + 'k') : '–';
    });
  }
  function hint() {
    if (over) return;
    const r = think(); showValues(r);
    const el = $('hint'); el.textContent = ARROWS[r.move]; el.style.display = 'flex';
    setTimeout(() => (el.style.display = 'none'), 700);
  }
  function aiStep() {
    const r = think(); showValues(r);
    if (r.move < 0 || !doMove(r.move)) { stopAuto(); return; }
    const delay = +$('speed').value;
    boardEl.parentElement.classList.toggle('fast', delay <= 10);
    timer = setTimeout(aiStep, delay);
  }
  function startAuto() {
    if (over) return;
    auto = true; $('auto').classList.add('on'); $('auto').textContent = '⏸ Pause'; aiStep();
  }
  function stopAuto() {
    auto = false; clearTimeout(timer); $('auto').classList.remove('on'); $('auto').textContent = '▶ Auto-play';
  }
  function updateButtons() { $('undo').disabled = !history.length; $('hint-btn').disabled = over; $('auto').disabled = over; }

  // ---------------------------------------------------------------- model loading
  function loadModel(doc, name) {
    try { net = new A.NN.Net(doc); } catch (e) { alert('Could not load model: ' + e.message); return false; }
    const m = net.meta.eval_greedy;
    $('model-info').textContent = `${name} · ${(net.W)} ch · ${net.blocks.length} blocks` +
      (m ? ` · greedy mean score ${Math.round(m.mean_score).toLocaleString()}, 2048 in ${(100 * (m.reach['2048'] || 0)).toFixed(0)}% of ${m.games} games` : '');
    const opt = $('engine').querySelector('option[value=nn]');
    opt.disabled = false; opt.textContent = 'Neural net (your model)';
    $('engine').value = 'nn'; syncEngine();
    return true;
  }
  function importFile(f) {
    if (!f) return;
    f.text().then((t) => {
      let doc;
      try { doc = JSON.parse(t); } catch (e) {
        alert(`${f.name} is not a model file. Pick model.json or best_model.json (last.pt is only for resuming training).`);
        return;
      }
      if (loadModel(doc, f.name)) remember({ doc, name: f.name });
    });
  }
  // The last imported model is kept in IndexedDB (too big for localStorage) so a reload keeps it.
  function store(mode, fn) {
    try {
      const open = indexedDB.open('2048ai', 1);
      open.onupgradeneeded = () => open.result.createObjectStore('model');
      open.onsuccess = () => fn(open.result.transaction('model', mode).objectStore('model'));
    } catch (e) { /* storage blocked: the model just has to be picked again */ }
  }
  const remember = (saved) => store('readwrite', (s) => s.put(saved, 'last'));
  const restore = () => store('readonly', (s) => {
    const get = s.get('last');
    get.onsuccess = () => { if (get.result && !net) loadModel(get.result.doc, get.result.name); };
  });
  function syncEngine() { $('depth-row').style.display = engine() === 'nn' ? 'none' : ''; showValues(null); }

  // ---------------------------------------------------------------- input
  const KEYS = { ArrowLeft: 0, ArrowRight: 1, ArrowUp: 2, ArrowDown: 3, a: 0, d: 1, w: 2, s: 3 };
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'SELECT' || e.metaKey || e.ctrlKey) return;
    if (e.key in KEYS) { e.preventDefault(); stopAuto(); doMove(KEYS[e.key]); }
    else if (e.key === 'h') hint();
    else if (e.key === 'u') undo();
    else if (e.key === 'n') newGame();
    else if (e.key === ' ') { e.preventDefault(); auto ? stopAuto() : startAuto(); }
  });
  let t0 = null;
  boardEl.addEventListener('touchstart', (e) => { t0 = e.touches[0]; }, { passive: true });
  boardEl.addEventListener('touchend', (e) => {
    if (!t0) return;
    const dx = e.changedTouches[0].clientX - t0.clientX, dy = e.changedTouches[0].clientY - t0.clientY;
    t0 = null;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < 24) return;
    stopAuto(); doMove(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 1 : 0) : dy > 0 ? 3 : 2);
  });
  boardEl.addEventListener('touchmove', (e) => e.preventDefault(), { passive: false });
  $('new').onclick = () => newGame(); $('again').onclick = () => newGame();
  $('undo').onclick = undo; $('hint-btn').onclick = hint;
  $('auto').onclick = () => (auto ? stopAuto() : startAuto());
  $('engine').onchange = syncEngine;
  $('load').onclick = () => $('file').click();
  $('file').onchange = (e) => { importFile(e.target.files[0]); e.target.value = ''; };
  document.body.addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('drop'); });
  document.body.addEventListener('dragleave', () => document.body.classList.remove('drop'));
  document.body.addEventListener('drop', (e) => {
    e.preventDefault(); document.body.classList.remove('drop');
    importFile(e.dataTransfer.files[0]);
  });

  // ---------------------------------------------------------------- start
  if (window.AI2048_MODEL) { loadModel(window.AI2048_MODEL, 'bundled model'); $('engine').value = 'search'; syncEngine(); }
  try {
    const saved = JSON.parse(localStorage.getItem('2048game'));
    if (saved && !saved.over) { rebuild(saved.b); score = saved.score; moves = saved.moves; setScore(); }
    else newGame();
  } catch (e) { newGame(); }
  updateButtons(); showValues(null);
  restore();
  window.addEventListener('resize', () => { for (const [id, el] of els) el.style.fontSize = ''; rebuild(boardOf()); });
})();

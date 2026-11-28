import { HNSW, bruteForce, run } from './hnsw';
import type { HnswEvent, Params, Scored, Vec2 } from './hnsw';
import { mulberry32 } from './hnsw/rng';
import { makeCenters, samplePoint } from './data';
import type { Distribution } from './data';
import { compareHeuristic, lostPoints } from './experiment';
import type { ExpResult } from './experiment';
import { narrate } from './narrate';
import { TWO_CLOUDS_PARAMS, TWO_CLOUDS_POINTS, TWO_CLOUDS_PROBE } from './presets';
import { Player } from './player';
import type { ApplyMode, Granularity, OpDef } from './player';
import { Highlight } from './viz/highlight';
import { Viz } from './viz/scene';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const input = (id: string) => $<HTMLInputElement>(id);

// ---------- состояние ----------

type Mode = 'insert' | 'search';
type Playback = 'auto' | 'manual' | 'instant';
let mode: Mode = 'insert';
let playback: Playback = 'manual';
let index = new HNSW(readParams());
let pointRng = mulberry32(index.params.seed * 7919 + 1);
let lastQuery: Vec2 | null = null;
let opStart = 0;
let searchK = 3;
let lastSearch: { recall: number; k: number; distCalls: number; n: number } | null = null;
let panelDirty = true;

const hl = new Highlight();
const viz = new Viz($('viewport'), index, hl);
const player = new Player(applyEvent, () => {
  // шаг назад: индекс уже откатан, сбрасываем подсветку и журнал операции, дальше она переиграется
  hl.reset();
  viz.clearFlashes();
  viz.dirtyGraph = true;
  opLog.innerHTML = '';
});
player.playing = false;

function readParams(): Partial<Params> {
  return {
    M: +input('M').value,
    efConstruction: +input('efc').value,
    mLScale: +input('ml').value,
    maxLevelCap: +input('layers').value - 1,
    heuristic: input('heuristic').checked,
    seed: Math.trunc(+input('seed').value) || 0,
  };
}

// ---------- распределение точек ----------

let distKind: 'uniform' | 'clusters' = 'uniform';
let centers = makeCenters(pointRng, +input('K').value);

function distribution(): Distribution {
  return distKind === 'uniform' ? { kind: 'uniform' } : { kind: 'clusters', centers, sigma: +input('sigma').value };
}

const randomPoint = (): Vec2 => samplePoint(pointRng, distribution());

// ---------- эксперимент и потерянные точки ----------

let lastExp: ExpResult | null = null;

/** Пересчитать «потерянные» точки текущего индекса, если включена подсветка. */
function refreshLost(): void {
  viz.lost = input('show-lost').checked ? new Set(lostPoints(index, +input('ef').value)) : new Set();
  viz.dirtyHl = true;
  panelDirty = true;
}

/** Индекс изменился — старые результаты сравнения больше не относятся к нему. */
function indexChanged(): void {
  lastExp = null;
  panelDirty = true;
}

function runCompare(): void {
  flushQueue();
  player.commit();
  if (!index.nodes.length) return;
  $('status').textContent = 'Строю два индекса и прогоняю запросы…';
  // даём браузеру отрисовать статус перед тяжёлым синхронным расчётом
  setTimeout(() => {
    const qrng = mulberry32(12345);
    const queries = Array.from({ length: 200 }, () => samplePoint(qrng, distribution()));
    const k = +input('k').value;
    const ef = +input('ef').value;
    lastExp = compareHeuristic(index.nodes, index.params, queries, k, ef);
    const [s, h] = lastExp.rows;
    const msg = `Эвристика выкл → вкл: recall@${k} ${s.recall.toFixed(2)} → ${h.recall.toFixed(2)}, потеряно точек ${s.lostIds.length} → ${h.lostIds.length}`;
    newOpLog();
    log(msg, 'op');
    $('status').textContent = msg;
    refreshLost();
  }, 30);
}

// ---------- события алгоритма → подсветка ----------

function applyEvent(e: HnswEvent, mode: ApplyMode): void {
  const instant = mode === 'instant';
  switch (e.t) {
    case 'begin':
      hl.reset();
      viz.clearFlashes();
      hl.op = e.op;
      hl.query = e.point;
      opStart = index.distCalls;
      if (e.op === 'insert') {
        hl.insertingId = e.id;
        viz.dirtyGraph = true;
      } else {
        searchK = e.k;
        lastSearch = null;
      }
      break;
    case 'enterLayer':
      if (e.prevLayer !== null) {
        for (const ep of e.eps) hl.trail.push({ a: ep, la: e.prevLayer, b: ep, lb: e.layer });
      }
      hl.clearLayerState();
      hl.layer = e.layer;
      hl.ef = e.ef;
      break;
    case 'visit':
      hl.visited.add(e.id);
      hl.probe = e.id;
      break;
    case 'expand':
      hl.current = e.id;
      hl.expanded.add(e.id);
      hl.probe = null;
      if (e.from !== null) hl.trail.push({ a: e.from, la: e.layer, b: e.id, lb: e.layer });
      break;
    case 'state':
      hl.cList = e.candidates;
      setW(e.results);
      break;
    case 'stop':
      hl.current = null;
      hl.probe = null;
      break;
    case 'layerDone':
      hl.cList = [];
      setW(e.results);
      break;
    case 'select':
      hl.chosen = new Set(e.chosen);
      hl.rejected = new Set(e.rejected);
      break;
    case 'connect':
      viz.dirtyEdges = true;
      if (mode === 'live') viz.flash(e.a, e.b, e.layer, 'connect');
      break;
    case 'prune':
      viz.dirtyEdges = true;
      if (mode === 'live') for (const r of e.removed) viz.flash(e.id, r, e.layer, 'prune');
      break;
    case 'newEntry':
      break;
    case 'result': {
      hl.final = e.results.map((s) => s.id);
      const truth = bruteForce(index.nodes, hl.query!, searchK).map((s) => s.id);
      hl.truth = truth;
      hl.layer = 0;
      hl.current = null;
      hl.probe = null;
      const found = new Set(hl.final);
      lastSearch = {
        recall: truth.filter((id) => found.has(id)).length,
        k: truth.length,
        distCalls: e.distCalls,
        n: index.nodes.length,
      };
      break;
    }
    case 'end':
      hl.current = null;
      hl.probe = null;
      if (e.op === 'insert') hl.query = null;
      break;
  }
  hl.distCalls = index.distCalls - opStart;
  if (e.t === 'begin' && e.op === 'insert') indexChanged();
  if (e.t === 'end' && e.op === 'insert' && input('show-lost').checked) refreshLost();
  viz.dirtyHl = true;
  panelDirty = true;

  const line = narrate(e);
  if (!line) return;
  const keyEvent = e.t === 'begin' || e.t === 'result' || e.t === 'end' || e.t === 'newEntry';
  if (!instant || keyEvent) log(line.text, line.cls);
  // на паузе в строке статуса показываем и мелкие шаги — иначе ручной шаг «по событию» не виден
  if (instant ? keyEvent && line.major : line.major || !player.playing) $('status').textContent = line.text.trim();
}

function setW(ws: Scored[]): void {
  hl.wList = ws;
  hl.results = new Set(ws.map((s) => s.id));
}

// ---------- журнал и панель состояния ----------

/** Журнал разбит на блоки по операциям: при шаге назад очищается и переигрывается только текущий. */
let opLog = document.createElement('div');

function newOpLog(): void {
  const el = $('log');
  opLog = document.createElement('div');
  el.appendChild(opLog);
  while (el.childElementCount > 40) el.firstElementChild!.remove();
}

function log(text: string, cls?: string): void {
  const div = document.createElement('div');
  div.textContent = text;
  if (cls) div.className = cls;
  if (!opLog.isConnected) newOpLog();
  opLog.appendChild(div);
  const el = $('log');
  el.scrollTop = el.scrollHeight;
}

function clearLog(): void {
  $('log').innerHTML = '';
  newOpLog();
}

const chips = (xs: Scored[], cls: string, max = 12) =>
  xs.length
    ? xs
        .slice(0, max)
        .map((s) => `<span class="chip ${cls}">#${s.id} · ${s.d.toFixed(2)}</span>`)
        .join('') + (xs.length > max ? `<span class="chip">+${xs.length - max}</span>` : '')
    : '<span class="chip">—</span>';

function renderPanel(): void {
  panelDirty = false;
  const n = index.nodes.length;
  $('count').textContent = String(n);
  const L = index.layerCount();
  const p = index.params;
  let html = `<h3>Индекс</h3>
    <div class="kv"><span>Точек / слоёв</span><b>${n} / ${L} <span class="sub">(макс ${p.maxLevelCap + 1})</span></b></div>
    <div class="kv"><span>Точка входа</span><b>${index.entry >= 0 ? '#' + index.entry : '—'}</b></div>
    <div class="kv"><span>M · Mmax₀ · mL</span><b>${p.M} · ${2 * p.M} · ${index.mL.toFixed(2)}</b></div>
    <div class="kv"><span>Эвристика</span><b>${p.heuristic ? 'вкл' : 'выкл'}</b></div>`;
  if (input('show-lost').checked) {
    const pct = n ? ((viz.lost.size / n) * 100).toFixed(1) : '0';
    html += `<div class="kv"><span>Потерянных точек</span><b class="${viz.lost.size ? 'bad' : 'good'}">${viz.lost.size} (${pct}%)</b></div>`;
  }
  if (lastExp) {
    const [s, h] = lastExp.rows;
    const cls = (a: number, b: number) => (a < b ? 'bad' : '');
    html += `<div class="big"><h3>Эвристика: выкл vs вкл</h3>
      <div class="sub">${lastExp.n} точек · ${lastExp.queries} запросов · k = ${lastExp.k} · ef = ${lastExp.ef}</div>
      <table>
        <tr><th></th><th>выкл</th><th>вкл</th></tr>
        <tr><td>Recall@${lastExp.k}</td><td class="${cls(s.recall, h.recall)}">${s.recall.toFixed(3)}</td><td class="${cls(h.recall, s.recall)}">${h.recall.toFixed(3)}</td></tr>
        <tr><td>Расстояний / запрос</td><td>${s.avgCalls.toFixed(0)}</td><td>${h.avgCalls.toFixed(0)}</td></tr>
        <tr><td>Потеряно точек</td><td class="${s.lostIds.length > h.lostIds.length ? 'bad' : ''}">${s.lostIds.length}</td><td class="${h.lostIds.length > s.lostIds.length ? 'bad' : ''}">${h.lostIds.length}</td></tr>
      </table></div>`;
  }

  if (hl.op) {
    const title =
      hl.op === 'insert' ? `Вставка #${hl.insertingId} (уровень ${index.nodes[hl.insertingId!]?.level})` : `Поиск k = ${searchK}`;
    html += `<div class="big"><h3>${title}</h3>
      <div class="kv"><span>Шаг</span><b class="step">${player.busy ? player.position : player.position ? player.position + ' · готово' : 'мгновенно'}</b></div>
      <div class="kv"><span>Слой</span><b>${hl.layer ?? '—'}${hl.layer !== null ? ` (ef = ${hl.ef})` : ''}</b></div>
      <div class="kv"><span>Вычислено расстояний</span><b>${hl.distCalls}</b></div>
      <div class="list"><div class="title">C — очередь кандидатов</div><div class="chips">${chips(hl.cList, 'c')}</div></div>
      <div class="list"><div class="title">W — лучшие найденные</div><div class="chips">${chips(hl.wList, 'w')}</div></div>`;
    if (lastSearch && hl.op === 'search') {
      const s = lastSearch;
      const pct = s.n ? Math.round((s.distCalls / s.n) * 100) : 0;
      html += `<div class="big">
        <div class="kv"><span>Recall@${s.k}</span><b class="${s.recall === s.k ? 'good' : 'bad'}">${s.recall} / ${s.k}</b></div>
        <div class="kv"><span>HNSW / перебор</span><b>${s.distCalls} / ${s.n} расст. (${pct}%)</b></div></div>`;
    }
    html += '</div>';
  }
  $('state').innerHTML = html;
}

// ---------- операции ----------

/**
 * Запуск операции. Перед ней снимаем снимок индекса, чтобы шаг назад мог откатить граф
 * и переиграть операцию заново (уровень новой точки фиксируем заранее — переигрывание детерминировано).
 */
function startOp(make: () => Generator<HnswEvent, unknown, void>, instant: boolean): void {
  player.commit();
  newOpLog();
  const snap = index.snapshot();
  const idx = index;
  const op: OpDef = { make, restore: () => idx.restore(snap) };
  player.start(op);
  const pb: Playback = instant ? 'instant' : playback;
  if (pb === 'instant') {
    player.commit();
  } else {
    togglePlay(pb === 'auto');
    if (pb === 'manual') player.step(); // сразу показать первый шаг
  }
  panelDirty = true;
}

function insertAt(p: Vec2, instant = false): void {
  flushQueue();
  player.commit();
  const level = index.randomLevel();
  const idx = index;
  startOp(() => idx.insert(p, level), instant);
}

function searchAt(q: Vec2, instant = false): void {
  flushQueue();
  lastQuery = q;
  $<HTMLButtonElement>('search-repeat').disabled = false;
  const k = +input('k').value;
  const ef = +input('ef').value;
  const idx = index;
  startOp(() => idx.search(q, k, ef), instant);
}

// ---------- массовое добавление: очередь, вставка порциями по кадрам ----------

type QPoint = { x: number; y: number; level?: number };
let queue: QPoint[] = [];
let qPos = 0;
let qDoneMsg = '';
let qLastDraw = 0;

/** Поставить точки в очередь на вставку без анимации. onDone — текст в журнал по окончании. */
function enqueue(points: QPoint[], doneMsg: string): void {
  player.commit();
  if (qPos >= queue.length) {
    queue = [];
    qPos = 0;
  }
  for (const p of points) queue.push(p);
  qDoneMsg = doneMsg;
  indexChanged();
  hl.reset();
  viz.clearFlashes();
}

/** Вставить часть очереди, уложившись в budgetMs. Возвращает true, если очередь опустела. */
function processQueue(budgetMs: number): boolean {
  if (qPos >= queue.length) return true;
  const t0 = performance.now();
  while (qPos < queue.length && performance.now() - t0 < budgetMs) {
    const p = queue[qPos++];
    run(index.insert(p, p.level));
  }
  const done = qPos >= queue.length;
  const now = performance.now();
  if (done || now - qLastDraw > 400) {
    qLastDraw = now;
    viz.dirtyGraph = true;
    panelDirty = true;
  }
  if (done) {
    const msg = qDoneMsg.replace('{n}', String(index.nodes.length)).replace('{L}', String(index.layerCount()));
    queue = [];
    qPos = 0;
    newOpLog();
    log(msg, 'op');
    $('status').textContent = msg;
    refreshLost();
  } else {
    $('status').textContent = `Добавление точек: ${qPos} / ${queue.length}…`;
  }
  return done;
}

/** Дождаться окончания очереди синхронно — перед любой другой операцией с индексом. */
function flushQueue(): void {
  processQueue(Infinity);
}

function addRandom(count: number): void {
  count = Math.max(0, Math.min(100000, Math.floor(count)));
  if (!count) return;
  const pts = Array.from({ length: count }, randomPoint);
  enqueue(pts, `Добавлено ${count} точек без анимации. Всего {n}, слоёв {L}`);
}

function replaceIndex(points: QPoint[], params: Partial<Params>, doneMsg: string): void {
  flushQueue();
  player.commit();
  index = new HNSW(params);
  viz.index = index;
  viz.dirtyGraph = true;
  panelDirty = true;
  enqueue(points, doneMsg);
  if (points.length <= 2000) flushQueue();
}

function rebuild(): void {
  flushQueue();
  const old = index.params;
  const p = { ...old, ...readParams() };
  // если распределение уровней не менялось (M, mL, seed те же) — сохраняем уровни точек:
  // тогда, например, переключение эвристики меняет только выбор соседей, и сравнение честное
  // уменьшение лимита слоёв тоже сохраняет уровни — они просто обрежутся при вставке;
  // при увеличении перебрасываем уровни заново (тот же seed вернёт исходные высоты)
  const keepLevels =
    p.M === old.M && p.mLScale === old.mLScale && p.seed === old.seed && p.maxLevelCap <= old.maxLevelCap;
  const pts = index.nodes.map((n) => ({ x: n.x, y: n.y, level: keepLevels ? n.level : undefined }));
  const exp = lastExp;
  const mL = p.mLScale / Math.log(Math.max(2, p.M));
  replaceIndex(
    pts,
    p,
    `Индекс перестроен ({n} точек): M = ${p.M}, efConstruction = ${p.efConstruction}, mL = ${mL.toFixed(2)}, эвристика ${p.heuristic ? 'вкл' : 'выкл'}`,
  );
  // сравнение на тех же точках и уровнях не зависит от текущей эвристики — оставляем его на экране
  if (keepLevels && p.efConstruction === old.efConstruction && p.maxLevelCap === old.maxLevelCap) lastExp = exp;
}

function reset(): void {
  queue = [];
  qPos = 0;
  replaceIndex([], readParams(), 'Индекс очищен');
  pointRng = mulberry32(index.params.seed * 7919 + 1);
  centers = makeCenters(pointRng, +input('K').value);
  refreshLost();
  lastQuery = null;
  $<HTMLButtonElement>('search-repeat').disabled = true;
  clearLog();
  $('status').textContent = 'Индекс пуст. Кликните по плоскости, чтобы добавить первую точку.';
}

function setMode(m: Mode): void {
  mode = m;
  $('mode-insert').classList.toggle('active', m === 'insert');
  $('mode-search').classList.toggle('active', m === 'search');
  $('mode-hint').textContent =
    m === 'insert'
      ? 'Кликните по любому слою — точка добавится в индекс'
      : 'Кликните по любому слою — там появится запрос, ищем ближайших соседей';
}

function togglePlay(force?: boolean): void {
  player.playing = force ?? !player.playing;
  $('play').textContent = player.playing ? '⏸ Пауза' : '▶ Пуск';
}

function stepForward(): void {
  togglePlay(false);
  player.step();
}

function stepBack(): void {
  togglePlay(false);
  player.back();
}

/** Сегментный переключатель: кнопки с data-v внутри контейнера. */
function bindSeg<T extends string>(id: string, initial: T, onChange: (v: T) => void): (v: T) => void {
  const root = $(id);
  const set = (v: T) => {
    root.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.classList.toggle('active', b.dataset.v === v));
    onChange(v);
  };
  root.querySelectorAll<HTMLButtonElement>('button').forEach((b) => (b.onclick = () => set(b.dataset.v as T)));
  set(initial);
  return set;
}

bindSeg<Playback>('playback', playback, (v) => {
  playback = v;
  if (v === 'instant') player.finish();
  else if (player.busy) togglePlay(v === 'auto');
});
const setGranularity = bindSeg<Granularity>('granularity', 'node', (v) => (player.granularity = v));

// ---------- привязка интерфейса ----------

function bindRange(id: string, out: string, fmt: (v: number) => string, onChange?: (v: number) => void): void {
  const el = input(id);
  const upd = () => ($(out).textContent = fmt(+el.value));
  el.addEventListener('input', () => {
    upd();
    onChange?.(+el.value);
  });
  upd();
}

let rebuildTimer = 0;
const scheduleRebuild = () => {
  clearTimeout(rebuildTimer);
  rebuildTimer = window.setTimeout(rebuild, 150);
};

bindRange('M', 'M-out', String, scheduleRebuild);
bindRange('efc', 'efc-out', String, scheduleRebuild);
bindRange('ml', 'ml-out', (v) => v.toFixed(1) + '×', scheduleRebuild);
bindRange('layers', 'layers-out', (v) => (v === 1 ? '1 (плоский NSW)' : String(v)), scheduleRebuild);
input('heuristic').addEventListener('change', rebuild);
input('seed').addEventListener('change', rebuild);
bindRange('k', 'k-out', String);
bindRange('ef', 'ef-out', String);
bindRange('K', 'K-out', String, (v) => (centers = makeCenters(pointRng, v)));
bindRange('sigma', 'sigma-out', (v) => v.toFixed(3));
const setDistribution = bindSeg<'uniform' | 'clusters'>('distribution', 'uniform', (v) => {
  distKind = v;
  $('cluster-opts').hidden = v !== 'clusters';
});
$('new-centers').onclick = () => (centers = makeCenters(pointRng, +input('K').value));
input('ef').addEventListener('change', () => input('show-lost').checked && refreshLost());
input('show-lost').addEventListener('change', refreshLost);
$('compare').onclick = runCompare;
$('preset-clusters').onclick = () => {
  // сценарий для митапа: кластеры + выключенная эвристика → видно потерянные точки и низкий recall
  input('M').value = '4';
  input('efc').value = '16';
  input('ml').value = '1';
  input('heuristic').checked = false;
  input('K').value = '10';
  input('sigma').value = '0.02';
  for (const id of ['M', 'efc', 'ml', 'K', 'sigma']) input(id).dispatchEvent(new Event('input'));
  clearTimeout(rebuildTimer);
  setDistribution('clusters');
  input('show-lost').checked = true;
  reset();
  addRandom(2000);
  flushQueue();
  runCompare();
};
$('preset-mini').onclick = () => {
  // 7 точек на одном слое, M = 2. Исходный граф одинаков при любой эвристике, отличается
  // только вставка пробной точки; эвристика — как в чекбоксе, чтобы показать оба варианта подряд
  input('M').value = String(TWO_CLOUDS_PARAMS.M);
  input('efc').value = String(TWO_CLOUDS_PARAMS.efConstruction);
  input('layers').value = String(TWO_CLOUDS_PARAMS.maxLevelCap + 1);
  for (const id of ['M', 'efc', 'layers']) input(id).dispatchEvent(new Event('input'));
  clearTimeout(rebuildTimer);
  setDistribution('uniform');
  input('show-lost').checked = false;
  input('ids').checked = true;
  input('ids').dispatchEvent(new Event('change'));
  reset();
  enqueue(
    TWO_CLOUDS_POINTS.map((p) => ({ ...p, level: 0 })),
    `Мини-пресет: {n} точек, M = ${TWO_CLOUDS_PARAMS.M}, эвристика ${input('heuristic').checked ? 'вкл' : 'выкл'}`,
  );
  flushQueue();
  viz.setView('top');
  setMode('insert');
  insertAt(TWO_CLOUDS_PROBE);
};
bindRange('speed', 'speed-out', (v) => {
  const s = 2 ** v;
  return (s < 1 ? s.toFixed(2) : s.toFixed(s % 1 ? 1 : 0)) + '×';
}, (v) => (player.speed = 2 ** v));
bindRange('gap', 'gap-out', (v) => v.toFixed(1), (v) => {
  viz.gap = v;
  viz.dirtyGraph = true;
});

$('mode-insert').onclick = () => setMode('insert');
$('mode-search').onclick = () => setMode('search');
$('add-1').onclick = (ev) => insertAt(randomPoint(), ev.shiftKey);
$('add-100').onclick = () => addRandom(100);
$('add-10000').onclick = () => addRandom(10000);
$('add-bulk').onclick = () => addRandom(+input('bulk-n').value);
input('bulk-n').addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter') {
    ev.preventDefault();
    addRandom(+input('bulk-n').value);
    input('bulk-n').blur();
  }
});
$('search-random').onclick = (ev) => searchAt(randomPoint(), ev.shiftKey);
$('search-repeat').onclick = (ev) => lastQuery && searchAt(lastQuery, ev.shiftKey);
$('reset').onclick = reset;
$('play').onclick = () => togglePlay();
$('step').onclick = stepForward;
$('back').onclick = stepBack;
$('t-step').onclick = stepForward;
$('t-back').onclick = stepBack;
$('finish').onclick = () => player.finish();
$('view-iso').onclick = () => viz.setView('iso');
$('view-side').onclick = () => viz.setView('side');
$('view-top').onclick = () => viz.setView('top');
$('pan-down').onclick = () => viz.panLayers(-1);
$('pan-up').onclick = () => viz.panLayers(1);
input('direction').addEventListener('change', () => {
  viz.showDirection = input('direction').checked;
  viz.dirtyEdges = true;
});
input('solo-layer').addEventListener('change', () => {
  viz.soloSearchLayer = input('solo-layer').checked;
  viz.dirtyHl = true;
});
input('pillars').addEventListener('change', () => {
  viz.showPillars = input('pillars').checked;
  viz.dirtyHl = true;
});
input('ids').addEventListener('change', () => {
  viz.showIds = input('ids').checked;
  viz.dirtyGraph = true;
});

$('export').onclick = () => {
  const data = {
    format: 'hnsw-demo/1',
    params: index.params,
    points: index.nodes.map((n) => ({ x: +n.x.toFixed(5), y: +n.y.toFixed(5), level: n.level })),
  };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: 'application/json' }));
  a.download = `hnsw-${index.nodes.length}pts-M${index.params.M}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
};
$('import').onclick = () => input('import-file').click();
input('import-file').addEventListener('change', async () => {
  const file = input('import-file').files?.[0];
  input('import-file').value = '';
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    const p = data.params as Params;
    input('M').value = String(p.M);
    input('efc').value = String(p.efConstruction);
    input('ml').value = String(p.mLScale);
    if (p.maxLevelCap !== undefined) input('layers').value = String(p.maxLevelCap + 1);
    input('heuristic').checked = p.heuristic;
    input('seed').value = String(p.seed);
    for (const id of ['M', 'efc', 'ml', 'layers']) input(id).dispatchEvent(new Event('input'));
    clearTimeout(rebuildTimer);
    replaceIndex(data.points, p, `Загружено {n} точек из ${file.name}`);
  } catch (err) {
    alert('Не удалось прочитать файл: ' + (err as Error).message);
  }
});

// снимаем фокус с кнопок/чекбоксов, чтобы пробел и Enter управляли плеером, а не «нажимали» их снова
const sidebar = $('sidebar');
sidebar.addEventListener('click', (ev) => {
  const t = ev.target as HTMLElement;
  if (t instanceof HTMLButtonElement || (t instanceof HTMLInputElement && t.type === 'checkbox')) t.blur();
});
sidebar.addEventListener('change', (ev) => {
  const t = ev.target as HTMLElement;
  if (t instanceof HTMLInputElement && t.type === 'range') t.blur();
});

// клик по сцене (не путаем с вращением камеры)
const canvas = viz.renderer.domElement;
let down: { x: number; y: number } | null = null;
canvas.addEventListener('pointerdown', (ev) => (down = ev.button === 0 ? { x: ev.clientX, y: ev.clientY } : null));
canvas.addEventListener('pointerup', (ev) => {
  if (!down || Math.hypot(ev.clientX - down.x, ev.clientY - down.y) > 5) return;
  down = null;
  const hit = viz.pick(ev.clientX, ev.clientY);
  if (!hit) return;
  // Shift + клик — одна операция мгновенно, без анимации
  if (mode === 'insert') insertAt(hit.p, ev.shiftKey);
  else searchAt(hit.p, ev.shiftKey);
});
canvas.addEventListener('pointermove', (ev) => viz.setGhost(ev.buttons ? null : viz.pick(ev.clientX, ev.clientY)));
canvas.addEventListener('pointerleave', () => viz.setGhost(null));

window.addEventListener('keydown', (ev) => {
  const t = ev.target as HTMLElement;
  if (t instanceof HTMLInputElement && t.type === 'number') return;
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
  switch (ev.key) {
    case ' ':
      togglePlay();
      break;
    case 'ArrowRight':
      stepForward();
      break;
    case 'ArrowLeft':
      stepBack();
      break;
    case 'Enter':
      player.finish();
      break;
    case '1':
      setMode('insert');
      break;
    case '2':
      setMode('search');
      break;
    case 'r':
    case 'R':
    case 'к':
    case 'К':
      if (mode === 'insert') insertAt(randomPoint(), ev.shiftKey);
      else searchAt(randomPoint(), ev.shiftKey);
      break;
    case 'PageDown':
    case '[':
    case 'х':
      viz.panLayers(-1);
      break;
    case 'PageUp':
    case ']':
    case 'ъ':
      viz.panLayers(1);
      break;
    case 'q':
    case 'й':
      setGranularity('event');
      break;
    case 'w':
    case 'ц':
      setGranularity('node');
      break;
    case 'e':
    case 'у':
      setGranularity('layer');
      break;
    default:
      return;
  }
  ev.preventDefault();
});

// ---------- старт ----------

addRandom(30);
flushQueue();
clearLog();
$('status').textContent = 'Построен индекс из 30 точек. Кликните по слою, чтобы добавить точку, или переключитесь в режим поиска.';
viz.setView('iso', false);

let last = performance.now();
let btnState = '';
function frame(now: number): void {
  processQueue(25);
  player.update(now - last);
  last = now;
  const st = `${player.busy}|${player.canBack}`;
  if (st !== btnState) {
    btnState = st;
    $<HTMLButtonElement>('step').disabled = !player.busy;
    $<HTMLButtonElement>('finish').disabled = !player.busy;
    $<HTMLButtonElement>('back').disabled = !player.canBack;
    $<HTMLButtonElement>('t-step').disabled = !player.busy;
    $<HTMLButtonElement>('t-back').disabled = !player.canBack;
    $('touch-steps').hidden = !player.busy && !player.canBack;
    panelDirty = true;
  }
  if (panelDirty) renderPanel();
  viz.tick(now);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

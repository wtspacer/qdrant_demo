import { mulberry32 } from './rng';
import type { HnswGen, HnswNode, Params, Purpose, Scored, Vec2 } from './types';

export * from './types';

export const DEFAULT_PARAMS: Params = {
  M: 4,
  efConstruction: 16,
  mLScale: 1,
  heuristic: true,
  seed: 42,
  maxLevelCap: 8,
};

export function dist(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Вставка в массив, отсортированный по возрастанию d. */
function insertSorted(arr: Scored[], s: Scored): void {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid].d < s.d) lo = mid + 1;
    else hi = mid;
  }
  arr.splice(lo, 0, s);
}

export interface Snapshot {
  nodes: HnswNode[];
  entry: number;
  maxLevel: number;
  distCalls: number;
}

const cloneNode = (n: HnswNode): HnswNode => ({ ...n, neighbors: n.neighbors.map((l) => l.slice()) });

/** Прогнать генератор до конца без анимации. */
export function run<T>(gen: HnswGen<T>): T {
  let r = gen.next();
  while (!r.done) r = gen.next();
  return r.value;
}

/**
 * HNSW по статье Malkov & Yashunin (2016).
 * Операции insert/search — генераторы: каждый шаг алгоритма отдаётся наружу
 * как событие, чтобы визуализация могла проигрывать его по шагам.
 * Состояние графа меняется ровно перед тем, как отдаётся соответствующее событие.
 */
export class HNSW {
  readonly params: Params;
  readonly nodes: HnswNode[] = [];
  entry = -1;
  maxLevel = -1;
  /** Счётчик вычислений расстояния (за всё время жизни индекса). */
  distCalls = 0;
  private rng: () => number;

  constructor(params: Partial<Params> = {}) {
    this.params = { ...DEFAULT_PARAMS, ...params };
    this.rng = mulberry32(this.params.seed);
  }

  get mL(): number {
    return this.params.mLScale / Math.log(Math.max(2, this.params.M));
  }

  maxConn(layer: number): number {
    return layer === 0 ? 2 * this.params.M : this.params.M;
  }

  randomLevel(): number {
    const u = this.rng();
    return Math.min(this.params.maxLevelCap, Math.floor(-Math.log(1 - u) * this.mL));
  }

  private d(a: Vec2, b: Vec2): number {
    this.distCalls++;
    return dist(a, b);
  }

  *insert(p: Vec2, forcedLevel?: number): HnswGen<number> {
    const { M, efConstruction, heuristic } = this.params;
    // ограничение числа слоёв действует и на заданный извне уровень (импорт, перестройка)
    const level = Math.min(this.params.maxLevelCap, forcedLevel ?? this.randomLevel());
    const id = this.nodes.length;
    const node: HnswNode = {
      id,
      x: p.x,
      y: p.y,
      level,
      neighbors: Array.from({ length: level + 1 }, () => []),
    };
    this.nodes.push(node);
    const start = this.distCalls;
    yield { t: 'begin', op: 'insert', point: { x: p.x, y: p.y }, id, level, mL: this.mL };

    if (this.entry < 0) {
      this.entry = id;
      this.maxLevel = level;
      yield { t: 'newEntry', id, level, prevLevel: -1 };
      yield { t: 'end', op: 'insert', distCalls: 0 };
      return id;
    }

    let ep = [this.entry];
    let prev: number | null = null;

    // Фаза 1: жадный спуск по слоям выше уровня новой точки.
    for (let l = this.maxLevel; l > level; l--) {
      yield { t: 'enterLayer', layer: l, eps: ep, ef: 1, prevLayer: prev, purpose: 'greedy' };
      const W = yield* this.searchLayer(p, ep, 1, l, 'greedy');
      ep = [W[0].id];
      prev = l;
    }

    // Фаза 2: на каждом слое точки ищем кандидатов и связываем.
    for (let l = Math.min(level, this.maxLevel); l >= 0; l--) {
      yield { t: 'enterLayer', layer: l, eps: ep, ef: efConstruction, prevLayer: prev, purpose: 'construct' };
      const W = yield* this.searchLayer(p, ep, efConstruction, l, 'construct');
      const { chosen, rejected } = this.selectNeighbors(p, W, M);
      yield {
        t: 'select',
        layer: l,
        chosen: chosen.map((s) => s.id),
        rejected: rejected.map((s) => s.id),
        heuristic,
        M,
      };

      for (const n of chosen) {
        const nb = this.nodes[n.id];
        node.neighbors[l].push(n.id);
        nb.neighbors[l].push(id);
        yield { t: 'connect', layer: l, a: id, b: n.id };

        const limit = this.maxConn(l);
        if (nb.neighbors[l].length > limit) {
          const scored = nb.neighbors[l]
            .map((x) => ({ id: x, d: this.d(nb, this.nodes[x]) }))
            .sort((a, b) => a.d - b.d);
          const keep = new Set(this.selectNeighbors(nb, scored, limit).chosen.map((s) => s.id));
          const removed = nb.neighbors[l].filter((x) => !keep.has(x));
          nb.neighbors[l] = nb.neighbors[l].filter((x) => keep.has(x));
          yield { t: 'prune', layer: l, id: n.id, removed, limit };
        }
      }
      ep = W.map((s) => s.id);
      prev = l;
    }

    if (level > this.maxLevel) {
      const prevLevel = this.maxLevel;
      this.entry = id;
      this.maxLevel = level;
      yield { t: 'newEntry', id, level, prevLevel };
    }
    yield { t: 'end', op: 'insert', distCalls: this.distCalls - start };
    return id;
  }

  *search(q: Vec2, k: number, ef: number): HnswGen<Scored[]> {
    const start = this.distCalls;
    const efEff = Math.max(ef, k);
    yield { t: 'begin', op: 'search', point: { x: q.x, y: q.y }, k, ef: efEff };
    if (this.entry < 0) {
      yield { t: 'result', results: [], distCalls: 0 };
      yield { t: 'end', op: 'search', distCalls: 0 };
      return [];
    }
    let ep = [this.entry];
    let prev: number | null = null;
    for (let l = this.maxLevel; l > 0; l--) {
      yield { t: 'enterLayer', layer: l, eps: ep, ef: 1, prevLayer: prev, purpose: 'greedy' };
      const W = yield* this.searchLayer(q, ep, 1, l, 'greedy');
      ep = [W[0].id];
      prev = l;
    }
    yield { t: 'enterLayer', layer: 0, eps: ep, ef: efEff, prevLayer: prev, purpose: 'search' };
    const W = yield* this.searchLayer(q, ep, efEff, 0, 'search');
    const res = W.slice(0, k);
    const distCalls = this.distCalls - start;
    yield { t: 'result', results: res, distCalls };
    yield { t: 'end', op: 'search', distCalls };
    return res;
  }

  /** SEARCH-LAYER (алгоритм 2): best-first поиск с шириной ef на одном слое. */
  *searchLayer(q: Vec2, eps: number[], ef: number, layer: number, purpose: Purpose): HnswGen<Scored[]> {
    const visited = new Set<number>();
    const parent = new Map<number, number | null>();
    const C: Scored[] = []; // очередь кандидатов на раскрытие (по возрастанию d)
    const W: Scored[] = []; // лучшие найденные, не больше ef (по возрастанию d)

    for (const id of eps) {
      if (visited.has(id)) continue;
      visited.add(id);
      parent.set(id, null);
      const d = this.d(q, this.nodes[id]);
      insertSorted(C, { id, d });
      insertSorted(W, { id, d });
      if (W.length > ef) W.pop();
      yield { t: 'visit', layer, id, from: null, d, accepted: true };
    }
    yield { t: 'state', layer, candidates: C.slice(), results: W.slice() };

    let stopped = false;
    while (C.length > 0) {
      const c = C.shift()!;
      const worst = W[W.length - 1];
      if (c.d > worst.d) {
        yield { t: 'stop', layer, nearestCandidate: c, worstResult: worst };
        stopped = true;
        break;
      }
      yield { t: 'expand', layer, id: c.id, from: parent.get(c.id) ?? null, d: c.d };
      for (const e of this.nodes[c.id].neighbors[layer] ?? []) {
        if (visited.has(e)) continue;
        visited.add(e);
        const d = this.d(q, this.nodes[e]);
        const accepted = W.length < ef || d < W[W.length - 1].d;
        if (accepted) {
          parent.set(e, c.id);
          insertSorted(C, { id: e, d });
          insertSorted(W, { id: e, d });
          if (W.length > ef) W.pop();
        }
        yield { t: 'visit', layer, id: e, from: c.id, d, accepted };
      }
      yield { t: 'state', layer, candidates: C.slice(), results: W.slice() };
    }
    if (!stopped) {
      yield { t: 'stop', layer, nearestCandidate: null, worstResult: W[W.length - 1] };
    }
    yield { t: 'layerDone', layer, results: W.slice(), purpose };
    return W.slice();
  }

  /**
   * Выбор M соседей из кандидатов (отсортированы по возрастанию d до base).
   * Простой вариант — M ближайших. Эвристика (алгоритм 4) берёт кандидата,
   * только если он ближе к base, чем к любому уже выбранному соседу —
   * так связи расходятся в разные стороны, а не сбиваются в кучу.
   */
  selectNeighbors(_base: Vec2, cands: Scored[], M: number): { chosen: Scored[]; rejected: Scored[] } {
    if (!this.params.heuristic) {
      return { chosen: cands.slice(0, M), rejected: cands.slice(M) };
    }
    const chosen: Scored[] = [];
    const rejected: Scored[] = [];
    for (const e of cands) {
      if (chosen.length >= M) {
        rejected.push(e);
        continue;
      }
      let good = true;
      for (const r of chosen) {
        if (this.d(this.nodes[e.id], this.nodes[r.id]) < e.d) {
          good = false;
          break;
        }
      }
      (good ? chosen : rejected).push(e);
    }
    return { chosen, rejected };
  }

  /** Снимок графа — для шага назад: восстановить и переиграть операцию заново. */
  snapshot(): Snapshot {
    return {
      nodes: this.nodes.map(cloneNode),
      entry: this.entry,
      maxLevel: this.maxLevel,
      distCalls: this.distCalls,
    };
  }

  restore(s: Snapshot): void {
    this.nodes.length = 0;
    for (const n of s.nodes) this.nodes.push(cloneNode(n));
    this.entry = s.entry;
    this.maxLevel = s.maxLevel;
    this.distCalls = s.distCalls;
  }

  // Синхронные обёртки.
  add(p: Vec2, level?: number): number {
    return run(this.insert(p, level));
  }

  knn(q: Vec2, k: number, ef: number): Scored[] {
    return run(this.search(q, k, ef));
  }

  layerCount(): number {
    let m = -1;
    for (const n of this.nodes) if (n.level > m) m = n.level;
    return m + 1;
  }
}

export function bruteForce(nodes: HnswNode[], q: Vec2, k: number): Scored[] {
  return nodes
    .map((n) => ({ id: n.id, d: dist(q, n) }))
    .sort((a, b) => a.d - b.d)
    .slice(0, k);
}

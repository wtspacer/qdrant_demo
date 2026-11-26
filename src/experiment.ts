import { HNSW, bruteForce } from './hnsw';
import type { HnswNode, Params, Vec2 } from './hnsw';

export interface ExpRow {
  heuristic: boolean;
  /** Средний recall@k по запросам. */
  recall: number;
  /** Среднее число вычислений расстояния на запрос. */
  avgCalls: number;
  /** Точки, которые индекс не находит по их собственным координатам. */
  lostIds: number[];
}

export interface ExpResult {
  n: number;
  queries: number;
  k: number;
  ef: number;
  rows: ExpRow[];
}

/** Точки, которые не находятся поиском «по самой себе» (k = 1). */
export function lostPoints(idx: HNSW, ef: number): number[] {
  const lost: number[] = [];
  const calls = idx.distCalls; // служебный прогон не должен попадать в счётчики операций
  for (const n of idx.nodes) {
    const r = idx.knn(n, 1, ef);
    if (!r.length || (r[0].id !== n.id && r[0].d > 0)) lost.push(n.id);
  }
  idx.distCalls = calls;
  return lost;
}

/**
 * Честное сравнение: те же точки в том же порядке, те же уровни (forcedLevel),
 * те же параметры и запросы — отличается только выбор соседей.
 */
export function compareHeuristic(
  nodes: HnswNode[],
  params: Params,
  queries: Vec2[],
  k: number,
  ef: number,
): ExpResult {
  const truth = queries.map((q) => new Set(bruteForce(nodes, q, k).map((s) => s.id)));
  const rows = [false, true].map((heuristic): ExpRow => {
    const idx = new HNSW({ ...params, heuristic });
    for (const n of nodes) idx.add(n, n.level);
    let hit = 0;
    let calls = 0;
    queries.forEach((q, i) => {
      const c0 = idx.distCalls;
      for (const s of idx.knn(q, k, ef)) if (truth[i].has(s.id)) hit++;
      calls += idx.distCalls - c0;
    });
    const kk = Math.min(k, nodes.length) || 1;
    return {
      heuristic,
      recall: queries.length ? hit / (queries.length * kk) : 1,
      avgCalls: queries.length ? calls / queries.length : 0,
      lostIds: lostPoints(idx, ef),
    };
  });
  return { n: nodes.length, queries: queries.length, k, ef, rows };
}

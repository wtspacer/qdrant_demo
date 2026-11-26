import { describe, expect, it } from 'vitest';
import { HNSW, bruteForce, run } from '../src/hnsw';
import type { HnswEvent } from '../src/hnsw';
import { mulberry32 } from '../src/hnsw/rng';

function randomPoints(n: number, seed: number) {
  const r = mulberry32(seed);
  return Array.from({ length: n }, () => ({ x: r() * 2 - 1, y: r() * 2 - 1 }));
}

function build(n: number, params: ConstructorParameters<typeof HNSW>[0] = {}) {
  const idx = new HNSW(params);
  for (const p of randomPoints(n, 7)) idx.add(p);
  return idx;
}

function recall(idx: HNSW, queries: { x: number; y: number }[], k: number, ef: number) {
  let hit = 0;
  for (const q of queries) {
    const truth = new Set(bruteForce(idx.nodes, q, k).map((s) => s.id));
    for (const s of idx.knn(q, k, ef)) if (truth.has(s.id)) hit++;
  }
  return hit / (queries.length * k);
}

describe('HNSW', () => {
  it('пустой индекс возвращает пустой результат', () => {
    expect(new HNSW().knn({ x: 0, y: 0 }, 5, 10)).toEqual([]);
  });

  for (const heuristic of [true, false]) {
    it(`высокий recall (heuristic=${heuristic})`, () => {
      const idx = build(1000, { M: 8, efConstruction: 100, heuristic });
      expect(recall(idx, randomPoints(100, 99), 10, 64)).toBeGreaterThan(0.95);
    });
  }

  it('инварианты графа: степени, петли, дубли, точка входа', () => {
    const idx = build(500, { M: 4, efConstruction: 32 });
    for (const n of idx.nodes) {
      expect(n.neighbors.length).toBe(n.level + 1);
      n.neighbors.forEach((list, l) => {
        expect(list.length).toBeLessThanOrEqual(idx.maxConn(l));
        expect(list).not.toContain(n.id);
        expect(new Set(list).size).toBe(list.length);
        for (const x of list) expect(idx.nodes[x].level).toBeGreaterThanOrEqual(l);
      });
    }
    expect(idx.nodes[idx.entry].level).toBe(idx.maxLevel);
    expect(Math.max(...idx.nodes.map((n) => n.level))).toBe(idx.maxLevel);
  });

  it('ограничение числа слоёв: и для случайных, и для заданных уровней', () => {
    const flat = build(1000, { M: 8, efConstruction: 100, maxLevelCap: 0 });
    expect(flat.layerCount()).toBe(1);
    expect(recall(flat, randomPoints(100, 99), 10, 64)).toBeGreaterThan(0.9);

    const capped = build(1000, { M: 2, maxLevelCap: 2 });
    expect(capped.layerCount()).toBeLessThanOrEqual(3);

    const forced = new HNSW({ maxLevelCap: 1 });
    forced.add({ x: 0, y: 0 }, 5);
    expect(forced.nodes[0].level).toBe(1);
    expect(forced.layerCount()).toBe(2);
  });

  it('детерминированность по seed', () => {
    const a = build(200, { seed: 5 });
    const b = build(200, { seed: 5 });
    expect(a.nodes.map((n) => n.neighbors)).toEqual(b.nodes.map((n) => n.neighbors));
  });

  it('поток событий согласован', () => {
    const idx = build(100, { M: 4 });
    const events: HnswEvent[] = [];
    const gen = idx.search({ x: 0.1, y: 0.2 }, 3, 8);
    for (let r = gen.next(); !r.done; r = gen.next()) events.push(r.value);
    expect(events[0].t).toBe('begin');
    expect(events.at(-1)!.t).toBe('end');
    const layers = events.filter((e) => e.t === 'enterLayer').map((e) => (e as { layer: number }).layer);
    expect(layers).toEqual(Array.from({ length: idx.maxLevel + 1 }, (_, i) => idx.maxLevel - i));
    const visits = events.filter((e) => e.t === 'visit').length;
    const result = events.find((e) => e.t === 'result') as { distCalls: number };
    expect(result.distCalls).toBe(visits);
  });

  it('snapshot/restore + переигрывание дают тот же поток событий (шаг назад)', () => {
    const idx = build(120, { M: 4 });
    const collect = (g: Generator<HnswEvent, unknown, void>) => {
      const out: HnswEvent[] = [];
      for (let r = g.next(); !r.done; r = g.next()) out.push(r.value);
      return out;
    };
    const snap = idx.snapshot();
    const level = idx.randomLevel();
    const p = { x: 0.3, y: -0.4 };
    const first = collect(idx.insert(p, level));
    const after = idx.snapshot();
    idx.restore(snap);
    expect(idx.nodes.length).toBe(120);
    const second = collect(idx.insert(p, level));
    expect(second).toEqual(first);
    expect(idx.snapshot()).toEqual(after);
  });

  it('forcedLevel воспроизводит граф при импорте', () => {
    const a = build(150);
    const b = new HNSW(a.params);
    for (const n of a.nodes) run(b.insert(n, n.level));
    expect(b.nodes.map((n) => n.neighbors)).toEqual(a.nodes.map((n) => n.neighbors));
  });
});

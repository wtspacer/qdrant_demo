import { describe, expect, it } from 'vitest';
import { HNSW } from '../src/hnsw';
import { lostPoints } from '../src/experiment';
import { TWO_CLOUDS_PARAMS, TWO_CLOUDS_POINTS, TWO_CLOUDS_PROBE } from '../src/presets';

function build(heuristic: boolean): HNSW {
  const idx = new HNSW({ ...TWO_CLOUDS_PARAMS, heuristic });
  for (const p of TWO_CLOUDS_POINTS) idx.add(p, 0);
  return idx;
}

const edges = (idx: HNSW) => idx.nodes.map((n) => [...n.neighbors[0]].sort((a, b) => a - b));

describe('мини-пресет «два облака»', () => {
  it('исходный граф одинаков с эвристикой и без неё', () => {
    const s = build(false);
    const h = build(true);
    expect(edges(h)).toEqual(edges(s));
    expect(lostPoints(s, 1)).toEqual([]);
  });

  it('вставка пробной точки: без эвристики #5 и #4, с эвристикой #5 и #6', () => {
    const s = build(false);
    expect(s.nodes[s.add(TWO_CLOUDS_PROBE, 0)].neighbors[0]).toEqual([5, 4]);
    const h = build(true);
    expect(h.nodes[h.add(TWO_CLOUDS_PROBE, 0)].neighbors[0]).toEqual([5, 6]);
  });

  it('на вставке пробной точки нет обрезки — отличаются только её связи', () => {
    for (const heuristic of [false, true]) {
      const idx = build(heuristic);
      const before = edges(idx);
      const events: string[] = [];
      const gen = idx.insert(TWO_CLOUDS_PROBE, 0);
      for (let r = gen.next(); !r.done; r = gen.next()) events.push(r.value.t);
      expect(events).not.toContain('prune');
      const probe = idx.nodes.length - 1;
      const after = edges(idx).slice(0, probe).map((l) => l.filter((x) => x !== probe));
      expect(after).toEqual(before);
    }
  });
});

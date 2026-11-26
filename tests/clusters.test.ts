import { describe, expect, it } from 'vitest';
import { HNSW } from '../src/hnsw';
import { mulberry32 } from '../src/hnsw/rng';
import { makeCenters, samplePoint } from '../src/data';
import type { Distribution } from '../src/data';
import { compareHeuristic, lostPoints } from '../src/experiment';

describe('кластеры: эвристика выбора соседей', () => {
  const rng = mulberry32(2);
  const dist: Distribution = { kind: 'clusters', centers: makeCenters(rng, 10), sigma: 0.02 };
  const base = new HNSW({ M: 4, efConstruction: 16, seed: 2 });
  for (let i = 0; i < 2000; i++) base.add(samplePoint(rng, dist));
  const queries = Array.from({ length: 200 }, () => samplePoint(rng, dist));
  const res = compareHeuristic(base.nodes, base.params, queries, 10, 20);
  const [simple, heur] = res.rows;

  it('с эвристикой recall высокий, без неё заметно ниже', () => {
    expect(heur.recall).toBeGreaterThan(0.95);
    expect(simple.recall).toBeLessThan(heur.recall - 0.15);
  });

  it('без эвристики больше «потерянных» точек', () => {
    expect(simple.lostIds.length).toBeGreaterThan(heur.lostIds.length);
  });

  it('стенд воспроизводит текущий индекс (те же уровни → тот же граф)', () => {
    expect(lostPoints(base, 20)).toEqual(heur.lostIds);
  });

  it('точки остаются в пределах слоя', () => {
    const d: Distribution = { kind: 'clusters', centers: [{ x: 0.95, y: -0.95 }], sigma: 0.2 };
    const r = mulberry32(1);
    for (let i = 0; i < 500; i++) {
      const p = samplePoint(r, d);
      expect(Math.abs(p.x)).toBeLessThanOrEqual(0.98);
      expect(Math.abs(p.y)).toBeLessThanOrEqual(0.98);
    }
  });
});

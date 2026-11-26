import type { Vec2 } from './hnsw';

export type Distribution =
  | { kind: 'uniform' }
  | { kind: 'clusters'; centers: Vec2[]; sigma: number };

const clamp = (v: number) => Math.max(-0.98, Math.min(0.98, v));

/** Стандартное нормальное (Бокс — Мюллер). */
export function gauss(rng: () => number): number {
  return Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
}

/** Центры кластеров, по возможности не ближе minSep друг к другу. */
export function makeCenters(rng: () => number, K: number, minSep = 0.28): Vec2[] {
  const centers: Vec2[] = [];
  for (let i = 0; i < K; i++) {
    let best: Vec2 = { x: 0, y: 0 };
    let bestSep = -1;
    for (let t = 0; t < 40; t++) {
      const c = { x: rng() * 1.6 - 0.8, y: rng() * 1.6 - 0.8 };
      const sep = Math.min(Infinity, ...centers.map((o) => Math.hypot(o.x - c.x, o.y - c.y)));
      if (sep > bestSep) {
        best = c;
        bestSep = sep;
      }
      if (sep >= minSep) break;
    }
    centers.push(best);
  }
  return centers;
}

export function samplePoint(rng: () => number, d: Distribution): Vec2 {
  if (d.kind === 'uniform') return { x: rng() * 1.9 - 0.95, y: rng() * 1.9 - 0.95 };
  const c = d.centers[Math.floor(rng() * d.centers.length)];
  return { x: clamp(c.x + gauss(rng) * d.sigma), y: clamp(c.y + gauss(rng) * d.sigma) };
}

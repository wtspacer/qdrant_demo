import type { Op, Scored, Vec2 } from '../hnsw';

/** Отрезок пути обхода: от (a, слой la) к (b, слой lb). Вертикальный, если a === b. */
export interface TrailSeg {
  a: number;
  la: number;
  b: number;
  lb: number;
}

/** Всё, что подсвечено в данный момент. Меняется событиями алгоритма. */
export class Highlight {
  op: Op | null = null;
  layer: number | null = null;
  ef = 0;
  query: Vec2 | null = null;
  insertingId: number | null = null;
  current: number | null = null;
  probe: number | null = null;
  visited = new Set<number>();
  /** Узлы, чьи списки соседей поиск просмотрел на текущем слое. */
  expanded = new Set<number>();
  results = new Set<number>();
  chosen = new Set<number>();
  rejected = new Set<number>();
  cList: Scored[] = [];
  wList: Scored[] = [];
  trail: TrailSeg[] = [];
  final: number[] = [];
  truth: number[] = [];
  distCalls = 0;
  summary: string | null = null;

  reset(): void {
    Object.assign(this, new Highlight());
  }

  clearLayerState(): void {
    this.current = null;
    this.probe = null;
    this.visited.clear();
    this.expanded.clear();
    this.results.clear();
    this.chosen.clear();
    this.rejected.clear();
    this.cList = [];
    this.wList = [];
  }
}

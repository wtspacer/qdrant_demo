export interface Vec2 {
  x: number;
  y: number;
}

export interface HnswNode extends Vec2 {
  id: number;
  /** Максимальный слой, на котором присутствует точка (0..level). */
  level: number;
  /** neighbors[layer] — список соседей на слое layer. */
  neighbors: number[][];
}

export interface Params {
  /** Число связей, которые получает новая точка на слое (на слое 0 допускается до 2·M). */
  M: number;
  /** Ширина поиска при построении. */
  efConstruction: number;
  /** Множитель нормировки уровней: mL = mLScale / ln(M). */
  mLScale: number;
  /** Эвристика выбора соседей (алгоритм 4 из статьи) вместо «M ближайших». */
  heuristic: boolean;
  seed: number;
  /** Максимальный номер слоя (слоёв не больше maxLevelCap + 1). 0 — плоский граф NSW без иерархии. */
  maxLevelCap: number;
}

export interface Scored {
  id: number;
  d: number;
}

export type Purpose = 'greedy' | 'construct' | 'search';
export type Op = 'insert' | 'search';

export type HnswEvent =
  | { t: 'begin'; op: 'insert'; point: Vec2; id: number; level: number; mL: number }
  | { t: 'begin'; op: 'search'; point: Vec2; k: number; ef: number }
  | { t: 'enterLayer'; layer: number; eps: number[]; ef: number; prevLayer: number | null; purpose: Purpose }
  /** Посчитано расстояние до узла. accepted — попал ли узел в кандидаты. */
  | { t: 'visit'; layer: number; id: number; from: number | null; d: number; accepted: boolean }
  /** Узел взят из очереди кандидатов, сейчас будут просмотрены его соседи. */
  | { t: 'expand'; layer: number; id: number; from: number | null; d: number }
  /** Снимок очереди кандидатов C и множества лучших W. */
  | { t: 'state'; layer: number; candidates: Scored[]; results: Scored[] }
  | { t: 'stop'; layer: number; nearestCandidate: Scored | null; worstResult: Scored }
  | { t: 'layerDone'; layer: number; results: Scored[]; purpose: Purpose }
  | { t: 'select'; layer: number; chosen: number[]; rejected: number[]; heuristic: boolean; M: number }
  | { t: 'connect'; layer: number; a: number; b: number }
  | { t: 'prune'; layer: number; id: number; removed: number[]; limit: number }
  | { t: 'newEntry'; id: number; level: number; prevLevel: number }
  | { t: 'result'; results: Scored[]; distCalls: number }
  | { t: 'end'; op: Op; distCalls: number };

export type HnswGen<T> = Generator<HnswEvent, T, void>;

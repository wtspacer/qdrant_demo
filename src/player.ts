import type { HnswEvent } from './hnsw';

type EventType = HnswEvent['t'];

/** Пауза после события при скорости 1× (мс). */
const DELAY: Record<EventType, number> = {
  begin: 1100,
  enterLayer: 1000,
  visit: 220,
  expand: 550,
  state: 150,
  stop: 900,
  layerDone: 500,
  select: 1300,
  connect: 380,
  prune: 900,
  newEntry: 1100,
  result: 700,
  end: 0,
};

export type Granularity = 'event' | 'node' | 'layer';

/** На каких событиях останавливается ручной шаг. */
const STOPS: Record<Granularity, Set<EventType>> = {
  event: new Set<EventType>([
    'begin', 'enterLayer', 'visit', 'expand', 'stop', 'layerDone',
    'select', 'connect', 'prune', 'newEntry', 'result', 'end',
  ]),
  node: new Set<EventType>(['begin', 'enterLayer', 'expand', 'stop', 'select', 'prune', 'newEntry', 'result', 'end']),
  layer: new Set<EventType>(['begin', 'enterLayer', 'select', 'newEntry', 'result', 'end']),
};

/**
 * live — обычный показ (со вспышками), replay — восстановление состояния при шаге назад
 * (без вспышек, но с журналом), instant — мгновенное выполнение (только итог).
 */
export type ApplyMode = 'live' | 'replay' | 'instant';

/** Операция, которую можно переиграть с начала: make() даёт свежий генератор, restore() откатывает индекс. */
export interface OpDef {
  make(): Generator<HnswEvent, unknown, void>;
  restore(): void;
}

/** Проигрывает поток событий алгоритма: авто, ручные шаги вперёд/назад, мгновенно. */
export class Player {
  playing = true;
  speed = 1;
  granularity: Granularity = 'node';
  private op: OpDef | null = null;
  private gen: Generator<HnswEvent, unknown, void> | null = null;
  private types: EventType[] = [];
  private wait = 0;

  constructor(
    private onEvent: (e: HnswEvent, mode: ApplyMode) => void,
    /** Вызывается перед переигрыванием операции с начала (шаг назад). */
    private onRestart: () => void,
  ) {}

  /** Операция ещё выполняется. */
  get busy(): boolean {
    return this.gen !== null;
  }

  /** Номер текущего шага (сколько событий применено). */
  get position(): number {
    return this.types.length;
  }

  get canBack(): boolean {
    return this.op !== null && this.types.length > 1;
  }

  start(op: OpDef): void {
    this.commit();
    this.op = op;
    this.gen = op.make();
    this.types = [];
    this.wait = 0;
  }

  /** Доиграть текущую операцию и забыть её историю (перед любым другим изменением индекса). */
  commit(): void {
    this.finish();
    this.op = null;
    this.types = [];
  }

  private next(mode: ApplyMode): HnswEvent | null {
    if (!this.gen) return null;
    const r = this.gen.next();
    if (r.done) {
      this.gen = null;
      return null;
    }
    this.types.push(r.value.t);
    this.onEvent(r.value, mode);
    return r.value;
  }

  /** Ручной шаг вперёд до ближайшего «значимого» события выбранного размера. */
  step(): void {
    const stops = STOPS[this.granularity];
    for (let e = this.next('live'); e; e = this.next('live')) {
      if (stops.has(e.t)) {
        this.wait = DELAY[e.t] / this.speed;
        return;
      }
    }
  }

  /** Шаг назад: откатить индекс и переиграть операцию до предыдущей точки остановки. */
  back(): void {
    if (!this.canBack) return;
    const stops = STOPS[this.granularity];
    let target = 1;
    for (let i = this.types.length - 2; i >= 1; i--) {
      if (stops.has(this.types[i])) {
        target = i + 1;
        break;
      }
    }
    this.seek(target);
  }

  private seek(n: number): void {
    const op = this.op!;
    op.restore();
    this.onRestart();
    this.gen = op.make();
    this.types = [];
    while (this.types.length < n && this.next('replay'));
    this.wait = 0;
  }

  /** Мгновенно доиграть текущую операцию до конца. */
  finish(): void {
    while (this.next('instant'));
  }

  update(dtMs: number): void {
    if (!this.playing || !this.gen) return;
    this.wait -= Math.min(dtMs, 100);
    let guard = 0;
    while (this.gen && this.wait <= 0 && guard++ < 400) {
      const e = this.next('live');
      if (e) this.wait += DELAY[e.t] / this.speed;
    }
  }
}

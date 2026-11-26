import type { HnswEvent } from './hnsw';

const f = (d: number) => d.toFixed(3);
const ids = (xs: number[]) => (xs.length ? xs.map((x) => '#' + x).join(', ') : '—');

export interface Line {
  text: string;
  /** Крупное событие — показываем в строке статуса, мелкие только в журнале. */
  major: boolean;
  cls?: string;
}

export function narrate(e: HnswEvent): Line | null {
  switch (e.t) {
    case 'begin':
      if (e.op === 'insert') {
        const p = Math.exp(-e.level / e.mL);
        return {
          text: `Вставка #${e.id}. Уровень = ⌊−ln(U)·mL⌋ = ${e.level} (P(уровень ≥ ${e.level}) ≈ ${(p * 100).toFixed(1)}%) → точка на слоях 0…${e.level}`,
          major: true,
          cls: 'op',
        };
      }
      return { text: `Поиск ${e.k} ближайших соседей запроса (ef = ${e.ef})`, major: true, cls: 'op' };
    case 'newEntry':
      return e.prevLevel < 0
        ? { text: `Индекс пуст — #${e.id} становится точкой входа`, major: true }
        : {
            text: `#${e.id} поднялась выше всех (слой ${e.level} > ${e.prevLevel}) — это новая точка входа`,
            major: true,
          };
    case 'enterLayer': {
      const from = e.prevLayer === null ? 'от точки входа ' : 'спуск, старт ';
      if (e.purpose === 'greedy')
        return { text: `Слой ${e.layer}: жадный поиск (ef = 1), ${from}${ids(e.eps)}`, major: true, cls: 'layer' };
      if (e.purpose === 'construct')
        return {
          text: `Слой ${e.layer}: ищем кандидатов в соседи (efConstruction = ${e.ef}), ${from}${ids(e.eps)}`,
          major: true,
          cls: 'layer',
        };
      return { text: `Слой 0: поиск с шириной ef = ${e.ef}, ${from}${ids(e.eps)}`, major: true, cls: 'layer' };
    }
    case 'expand':
      return { text: `Раскрываем #${e.id} (d = ${f(e.d)}) — смотрим его соседей`, major: true };
    case 'visit':
      return {
        text: `  #${e.id}: d = ${f(e.d)}${e.accepted ? ' → в кандидаты' : ' — хуже худшего из W, пропуск'}`,
        major: false,
        cls: e.accepted ? 'ok' : 'skip',
      };
    case 'state':
      return null;
    case 'stop':
      return e.nearestCandidate
        ? {
            text: `Стоп: ближайший кандидат #${e.nearestCandidate.id} (${f(e.nearestCandidate.d)}) дальше худшего в W #${e.worstResult.id} (${f(e.worstResult.d)}) — улучшить нельзя`,
            major: true,
          }
        : { text: `Стоп: кандидаты закончились`, major: true };
    case 'layerDone':
      if (e.purpose === 'greedy')
        return {
          text: `Ближайшая на слое ${e.layer}: #${e.results[0].id} → спускаемся на слой ${e.layer - 1}`,
          major: true,
        };
      return { text: `Слой ${e.layer}: найдено ${e.results.length} кандидатов: ${ids(e.results.map((r) => r.id))}`, major: false };
    case 'select':
      return e.heuristic
        ? {
            text: `Выбор соседей (эвристика, M = ${e.M}): берём ${ids(e.chosen)}; отброшены ${ids(e.rejected)} — они ближе к уже выбранным, чем к новой точке`,
            major: true,
            cls: 'select',
          }
        : { text: `Выбор соседей: ${e.M} ближайших — ${ids(e.chosen)}`, major: true, cls: 'select' };
    case 'connect':
      return { text: `  Ребро #${e.a} ↔ #${e.b} (слой ${e.layer})`, major: false, cls: 'ok' };
    case 'prune':
      return {
        text: `У #${e.id} больше ${e.limit} связей на слое ${e.layer} — обрезаем: удалены ${ids(e.removed)}`,
        major: true,
        cls: 'prune',
      };
    case 'result':
      return {
        text: `Результат: ${ids(e.results.map((r) => r.id))} · вычислено ${e.distCalls} расстояний`,
        major: true,
        cls: 'op',
      };
    case 'end':
      return e.op === 'insert'
        ? { text: `Вставка завершена: ${e.distCalls} вычислений расстояния`, major: true, cls: 'op' }
        : null;
  }
}

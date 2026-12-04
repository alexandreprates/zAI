// Parsed metrics of a run (pure). Points are split once into per-key columns sorted by step;
// screens read the columns and never touch the 15 MB point list again.

import type { MetricPoint } from "./types";

export interface RawSeries {
  model: string;
  key: string;
  /** Ascending, unique. */
  steps: number[];
  /** Unix seconds of each point. */
  walls: number[];
  values: number[];
}

/** Wall time -> step, for placing things that only have a timestamp (replays). */
export interface Clock {
  walls: number[];
  steps: number[];
}

export interface RunMetrics {
  runId: string;
  /** Keyed by `rawId(model, key)`. */
  series: Map<string, RawSeries>;
  /** Earliest wall time of the run (`Infinity` while empty). */
  minWall: number;
  clock: Clock;
  /** Series the clock is built from (`null` while empty). */
  clockSource: string | null;
}

export const rawId = (model: string, key: string): string => `${model}:${key}`;

function insert(s: RawSeries, step: number, wall: number, value: number): void {
  const n = s.steps.length;
  if (n === 0 || step > s.steps[n - 1]) {
    s.steps.push(step);
    s.walls.push(wall);
    s.values.push(value);
    return;
  }
  // Out of order or a repeated step (rare): binary search, the later point wins.
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (s.steps[mid] < step) lo = mid + 1;
    else hi = mid;
  }
  if (s.steps[lo] === step) {
    s.walls[lo] = wall;
    s.values[lo] = value;
  } else {
    s.steps.splice(lo, 0, step);
    s.walls.splice(lo, 0, wall);
    s.values.splice(lo, 0, value);
  }
}

function buildClock(m: RunMetrics): void {
  // The human trainer logs every iteration; fall back to the densest series of any model.
  let best: RawSeries | null = null;
  let bestHuman = false;
  for (const s of m.series.values()) {
    const human = s.model === "human";
    if (!best || (human && !bestHuman) || (human === bestHuman && s.steps.length > best.steps.length)) {
      best = s;
      bestHuman = human;
    }
  }
  m.clockSource = best ? rawId(best.model, best.key) : null;
  if (!best) {
    m.clock = { walls: [], steps: [] };
    return;
  }
  const { walls, steps } = best;
  const order = walls.map((_, i) => i).sort((a, b) => walls[a] - walls[b]);
  m.clock = { walls: order.map((i) => walls[i]), steps: order.map((i) => steps[i]) };
}

export function emptyMetrics(runId: string): RunMetrics {
  return { runId, series: new Map(), minWall: Infinity, clock: { walls: [], steps: [] }, clockSource: null };
}

/** Adds one point; returns whether its series is new. */
export function appendPoint(
  m: RunMetrics,
  model: string,
  key: string,
  step: number,
  wall: number,
  value: number | null,
): boolean {
  if (typeof value !== "number" || !Number.isFinite(value)) return false;
  const id = rawId(model, key);
  let s = m.series.get(id);
  const fresh = !s;
  if (!s) {
    s = { model, key, steps: [], walls: [], values: [] };
    m.series.set(id, s);
  }
  insert(s, step, wall, value);
  if (wall < m.minWall) m.minWall = wall;
  if (id === m.clockSource) {
    const n = m.clock.walls.length;
    if (n === 0 || wall >= m.clock.walls[n - 1]) {
      m.clock.walls.push(wall);
      m.clock.steps.push(step);
    }
  }
  return fresh;
}

/** Splits a run's points into series (one pass) and builds its clock. */
export function buildMetrics(runId: string, points: readonly MetricPoint[]): RunMetrics {
  const m = emptyMetrics(runId);
  for (const p of points) appendPoint(m, p.model, p.key, p.step, p.wall_time, p.value);
  buildClock(m);
  return m;
}

/** Call after appending to a run that had no clock yet (it was empty when loaded). */
export function ensureClock(m: RunMetrics): void {
  if (m.clockSource === null && m.series.size > 0) buildClock(m);
}

/** Step of the last clock point at or before unix time `t`; `null` before the first one. */
export function stepAtTime(clock: Clock, t: number): number | null {
  let lo = 0;
  let hi = clock.walls.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (clock.walls[mid] <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo === 0 ? null : clock.steps[lo - 1];
}

/** Last point of a series, or `null`. */
export function lastPoint(m: RunMetrics, model: string, key: string): { step: number; value: number } | null {
  const s = m.series.get(rawId(model, key));
  if (!s || s.steps.length === 0) return null;
  const i = s.steps.length - 1;
  return { step: s.steps[i], value: s.values[i] };
}

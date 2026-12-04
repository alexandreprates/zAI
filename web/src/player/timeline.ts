// Time, tick and marker maths of the player (pure). A tick is one decision of the simulation
// (`SnapshotFrame.tick`, the unit of the `seek` command); `decision_dt` seconds each.

import { FEAR_FAR_M } from "../fear";

/** Playback speeds offered by the transport bar, slowest first. */
export const SPEEDS: readonly number[] = [0.5, 1, 2, 4, 8, 16];

/** `mm:ss` of a duration in seconds (minutes keep growing past 59). */
export function fmtMmSs(seconds: number): string {
  // The epsilon absorbs the float drift of accumulated 0.1 s ticks (149.99998 is 02:30).
  const s = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds + 1e-3 : 0));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

export function clampTick(tick: number, total: number): number {
  return Math.max(0, Math.min(Math.max(0, total), Math.round(tick)));
}

/** Tick reached by moving `seconds` (negative: back) from `tick`. */
export function seekBySeconds(tick: number, seconds: number, decisionDt: number, total: number): number {
  const ticks = decisionDt > 0 ? Math.round(seconds / decisionDt) : 0;
  return clampTick(tick + ticks, total);
}

/** Position of a tick on the scrubber, in [0, 1]. */
export function tickFraction(tick: number, total: number): number {
  return total > 0 ? Math.max(0, Math.min(1, tick / total)) : 0;
}

/** Tick under a scrubber position in [0, 1] (clamped outside). */
export function tickAtFraction(fraction: number, total: number): number {
  return clampTick(fraction * total, total);
}

/** The next slower (`dir` -1) or faster (+1) speed; unknown speeds snap to the nearest one. */
export function stepSpeed(current: number, dir: -1 | 1, speeds: readonly number[] = SPEEDS): number {
  let i = speeds.indexOf(current);
  if (i < 0) {
    i = 0;
    for (let k = 1; k < speeds.length; k++) {
      if (Math.abs(speeds[k] - current) < Math.abs(speeds[i] - current)) i = k;
    }
  }
  return speeds[Math.max(0, Math.min(speeds.length - 1, i + dir))];
}

/** The `?t=` deep-link value: a non-negative integer tick, or `null`. */
export function parseTick(value: string | undefined | null): number | null {
  if (value === undefined || value === null || !/^\d+$/.test(value)) return null;
  return Number(value);
}

export type MarkerKind = "door" | "food";

export interface Marker {
  tick: number;
  kind: MarkerKind;
}

/** Noise kinds of `SnapshotFrame.events` that become markers (walking, 0, does not). */
const EVENT_KINDS: Record<number, MarkerKind> = { 1: "food", 2: "door" };

/**
 * Adds the markers of one snapshot's events to `markers` (kept sorted by tick, one per tick and
 * kind, so replayed or re-sought frames add nothing). Tick 0 is skipped: its pickup noise is
 * the spawn noise rule, not a pickup. Returns whether anything was added.
 */
export function addEventMarkers(
  markers: Marker[],
  tick: number,
  events: readonly (readonly number[])[],
): boolean {
  if (tick <= 0) return false;
  let added = false;
  for (const ev of events) {
    const kind = EVENT_KINDS[ev[0]];
    if (!kind) continue;
    if (markers.some((m) => m.tick === tick && m.kind === kind)) continue;
    let i = markers.length;
    while (i > 0 && markers[i - 1].tick > tick) i--;
    markers.splice(i, 0, { tick, kind });
    added = true;
  }
  return added;
}

/** The marker closest to `tick` within `tolerance` ticks, or `null`. */
export function nearestMarker(markers: readonly Marker[], tick: number, tolerance: number): Marker | null {
  let best: Marker | null = null;
  for (const m of markers) {
    const d = Math.abs(m.tick - tick);
    if (d <= tolerance && (!best || d < Math.abs(best.tick - tick))) best = m;
  }
  return best;
}

/** Inclusive tick range `[from, to]`. */
export type TickRange = [number, number];

/**
 * Adds one tick to a sorted list of disjoint ranges, merging with neighbours (the "zombie
 * close" band of the scrubber grows as frames arrive). Returns whether the list changed.
 */
export function addTick(ranges: TickRange[], tick: number): boolean {
  let i = 0;
  while (i < ranges.length && ranges[i][1] < tick - 1) i++;
  if (i === ranges.length) {
    ranges.push([tick, tick]);
    return true;
  }
  const r = ranges[i];
  if (tick >= r[0] && tick <= r[1]) return false;
  if (tick < r[0] - 1) {
    ranges.splice(i, 0, [tick, tick]);
    return true;
  }
  if (tick === r[0] - 1) r[0] = tick;
  else r[1] = tick; // tick === r[1] + 1
  const next = ranges[i + 1];
  if (next && next[0] <= r[1] + 1) {
    r[1] = Math.max(r[1], next[1]);
    ranges.splice(i + 1, 1);
  }
  return true;
}

/** Distance from the human to the nearest zombie, in metres (`Infinity` without zombies). */
export function nearestZombie(human: { x: number; y: number }, zombies: readonly (readonly number[])[]): number {
  let nearest = Infinity;
  for (const z of zombies) nearest = Math.min(nearest, Math.hypot(z[0] - human.x, z[1] - human.y));
  return nearest;
}

/** A zombie is close enough for the human to look scared (`fear.ts`). */
export function inDanger(human: { x: number; y: number }, zombies: readonly (readonly number[])[]): boolean {
  return nearestZombie(human, zombies) < FEAR_FAR_M;
}

/** Movement speed factor of a human carrying `carried` packages (PRD: -20% each, linear). */
export function carrySpeed(carried: number): number {
  return Math.max(0, 1 - 0.2 * carried);
}

/**
 * A trailing throttle: `call` runs `fn` at most once per `ms`, always with the latest
 * arguments; `flush` runs a pending call now, `cancel` drops it.
 */
export function throttle<A extends unknown[]>(
  fn: (...args: A) => void,
  ms: number,
  now: () => number = () => performance.now(),
  timers: { set: (cb: () => void, ms: number) => number; clear: (id: number) => void } = {
    set: (cb, t) => window.setTimeout(cb, t),
    clear: (id) => window.clearTimeout(id),
  },
): { call: (...args: A) => void; flush: () => void; cancel: () => void } {
  let last = -Infinity;
  let pending: A | null = null;
  let timer: number | null = null;
  const run = (): void => {
    if (timer !== null) timers.clear(timer);
    timer = null;
    if (!pending) return;
    const args = pending;
    pending = null;
    last = now();
    fn(...args);
  };
  return {
    call(...args: A): void {
      pending = args;
      const wait = last + ms - now();
      if (wait <= 0) run();
      else if (timer === null) timer = timers.set(run, wait);
    },
    flush: run,
    cancel(): void {
      if (timer !== null) timers.clear(timer);
      timer = null;
      pending = null;
    },
  };
}

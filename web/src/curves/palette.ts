// Chart colours by job (pure): sides own their hue, baselines are neutral and dashed, `_zN`
// series take a ramp of the side's hue, everything else the categorical list in fixed order.

import type { ChartDef } from "./grouping";

export const HUMAN = "#5b9df0";
export const ZOMBIE = "#86ab2c";
export const ARENA = "#c2910f";
export const BASELINE = "#a9ad9f";
export const BASELINE_DASH = [6, 4];
export const COMPARE_DASH = [3, 3];

/** Categorical colours, never cycled; slots 5-8 carry a dash so they survive CVD. */
export const SERIES = ["#5b9df0", "#e0793a", "#2fb5a0", "#c2910f", "#e0609a", "#86ab2c", "#9a88ee", "#ef6461"];
export const DASH: (number[] | undefined)[] = [undefined, undefined, undefined, undefined, [8, 3], [8, 3], [2, 3], [2, 3]];

const ENTITY: Record<string, string> = { human: HUMAN, zombie: ZOMBIE, arena: ARENA };

/** Light, base, dark of each hue: fewest to most zombies. */
const RAMPS: Record<string, [string, string, string]> = {
  human: ["#a9cdfa", "#5b9df0", "#2f6fc4"],
  zombie: ["#c5dd7a", "#86ab2c", "#5a7a14"],
  arena: ["#ecd08a", "#c2910f", "#8a6508"],
};
const NEUTRAL_RAMP: [string, string, string] = ["#d5d8cc", "#a9ad9f", "#70766b"];

/** Linear RGB mix of two `#rrggbb` colours. */
export function mix(a: string, b: string, t: number): string {
  const ca = [1, 3, 5].map((i) => parseInt(a.slice(i, i + 2), 16));
  const cb = [1, 3, 5].map((i) => parseInt(b.slice(i, i + 2), 16));
  return `#${ca.map((v, i) => Math.round(v + (cb[i] - v) * t).toString(16).padStart(2, "0")).join("")}`;
}

/** Colour of zombie count `n`, the same on every chart: 2 is the light end, 16+ the dark. */
export function rampColor(entity: string, n: number, baseline = false): string {
  const ramp = baseline ? NEUTRAL_RAMP : (RAMPS[entity] ?? RAMPS.arena);
  const t = Math.min(1, Math.max(0, (n - 2) / 14)) * 2;
  return t <= 1 ? mix(ramp[0], ramp[1], t) : mix(ramp[1], ramp[2], t - 1);
}

export interface SeriesStyle {
  color: string;
  dash?: number[];
}

/** Colour and dash of every series of a chart, by series id. */
export function chartStyles(def: ChartDef): Map<string, SeriesStyle> {
  const out = new Map<string, SeriesStyle>();
  const used = new Set<string>();
  let slot = 0;
  let countRank = 0;
  for (const s of def.series) {
    if (s.zombies !== null) {
      // Neighbouring counts are close in lightness: alternate a dash as a second cue.
      const dash = s.baseline ? BASELINE_DASH : countRank % 2 === 1 ? [8, 3] : undefined;
      if (!s.baseline) countRank++;
      out.set(s.id, { color: rampColor(s.entity, s.zombies, s.baseline), dash });
      continue;
    }
    if (s.baseline) {
      out.set(s.id, { color: BASELINE, dash: BASELINE_DASH });
      continue;
    }
    const own = ENTITY[s.entity];
    if (own && !used.has(own)) {
      used.add(own);
      out.set(s.id, { color: own });
      continue;
    }
    while (slot < SERIES.length - 1 && used.has(SERIES[slot])) slot++;
    used.add(SERIES[slot]);
    out.set(s.id, { color: SERIES[slot], dash: DASH[slot] });
  }
  return out;
}

/** `#rrggbb` with an alpha byte appended. */
export function withAlpha(hex: string, alpha: number): string {
  return hex + Math.round(Math.min(1, Math.max(0, alpha)) * 255).toString(16).padStart(2, "0");
}

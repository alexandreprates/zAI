// Pure helpers of the League tab: short snapshot labels, the diverging cross-play colour, the
// order of entries and the rows of the tactics table.

import { mix } from "./curves/palette";
import type { ArenaEntry, ArenaTactics } from "./types";

/** Column / row header of a cross-play entry: `h0014` stays, `zombie-scripted` -> `scr`,
 * `human-s0_small-final` -> `s0_small·fin`. The full id goes in the tooltip. */
export function shortId(id: string): string {
  if (/^[hz]\d+$/.test(id)) return id;
  let s = id.replace(/^(human|zombie)-/, "");
  if (s === "scripted") return "scr";
  if (s === "random") return "rnd";
  s = s.replace(/-final$/, "·fin").replace(/-starter$/, "·start");
  return s.length > 12 ? `${s.slice(0, 11)}…` : s;
}

const ZOMBIES_WIN = "#86ab2c";
const EVEN = "#2b3431";
const HUMAN_WINS = "#5b9df0";

/** Human score 0 (zombies win, lime) .. 0.5 (neutral) .. 1 (the human wins, blue). */
export function scoreColor(score: number): string {
  const t = Math.min(1, Math.max(0, score));
  return t < 0.5 ? mix(ZOMBIES_WIN, EVEN, t * 2) : mix(EVEN, HUMAN_WINS, (t - 0.5) * 2);
}

/** Ids of one side in training order (bots and seeds first, then snapshots by steps). */
export function orderIds(ids: Iterable<string>, entries: ReadonlyMap<string, ArenaEntry>): string[] {
  return [...new Set(ids)].sort(
    (a, b) => (entries.get(a)?.steps ?? 0) - (entries.get(b)?.steps ?? 0) || a.localeCompare(b, undefined, { numeric: true }),
  );
}

export interface TacticRow {
  side: string;
  name: string;
  learned: number | null;
  baseline: number | null;
  reference: number | null;
  /** learned - baseline. */
  delta: number | null;
}

const num = (v: number | null | undefined): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** Rows of the tactics table: one per metric, human first. */
export function tacticRows(t: ArenaTactics): TacticRow[] {
  const keys = new Set([...Object.keys(t.latest ?? {}), ...Object.keys(t.baseline ?? {}), ...Object.keys(t.reference ?? {})]);
  return [...keys]
    .map((key) => {
      const cut = key.indexOf("/");
      const learned = num(t.latest?.[key]);
      const baseline = num(t.baseline?.[key]);
      return {
        side: cut < 0 ? "" : key.slice(0, cut),
        name: cut < 0 ? key : key.slice(cut + 1),
        learned,
        baseline,
        reference: num(t.reference?.[key]),
        delta: learned !== null && baseline !== null ? learned - baseline : null,
      };
    })
    .sort((a, b) => a.side.localeCompare(b.side) || a.name.localeCompare(b.name));
}

// Filtering, sorting and grouping of the episode / replay browser (pure). The filters live in
// the route's query: `kind=`, `outcome=a,b`, `door=1`, `z=8,12`, `it=a-b`, `q=`, `sort=`.

import { episodeIndex, episodeKind, episodeName, episodeZombies, outcomeName, type EpisodeKind, type OutcomeName } from "../episodes";
import type { ReplaySummary } from "../types";

/** Seconds per decision (`action_repeat` 5 x 0.1 s physics ticks): replay summaries carry only
 * the number of decisions. The player uses the stream's own `decision_dt`. */
export const DECISION_DT_S = 0.5;

export type KindFilter = "all" | "train" | "door" | "flag";
export type SortKey = "newest" | "oldest" | "longest" | "shortest";

export const KINDS: readonly KindFilter[] = ["all", "train", "door", "flag"];
export const OUTCOMES: readonly OutcomeName[] = ["caught", "starved", "survived"];
export const SORTS: readonly SortKey[] = ["newest", "oldest", "longest", "shortest"];
/** Query keys owned by the browser (everything else, such as `t`, belongs to the player). */
export const FILTER_KEYS = ["kind", "outcome", "door", "z", "it", "q", "sort"] as const;

export interface EpisodeFilters {
  kind: KindFilter;
  /** Empty: any outcome. */
  outcomes: OutcomeName[];
  /** Only episodes in which the human closed a door. */
  door: boolean;
  /** Empty: any zombie count (a non-empty list hides episodes whose count is unknown). */
  zombies: number[];
  itMin: number | null;
  itMax: number | null;
  /** Text search over id and models. */
  q: string;
  sort: SortKey;
}

export const NO_FILTERS: EpisodeFilters = {
  kind: "all",
  outcomes: [],
  door: false,
  zombies: [],
  itMin: null,
  itMax: null,
  q: "",
  sort: "newest",
};

type Query = Record<string, string>;

const int = (s: string | undefined): number | null => (s !== undefined && /^\d+$/.test(s) ? Number(s) : null);

/** Reads the filters of a query; unknown values fall back to "no filter". */
export function filtersFromQuery(query: Query, defaultSort: SortKey = "newest"): EpisodeFilters {
  const kind = (KINDS as readonly string[]).includes(query.kind ?? "") ? (query.kind as KindFilter) : "all";
  const outcomes = (query.outcome ?? "")
    .split(",")
    .filter((o): o is OutcomeName => (OUTCOMES as readonly string[]).includes(o));
  const zombies = (query.z ?? "")
    .split(",")
    .map((s) => int(s))
    .filter((n): n is number => n !== null);
  const range = (query.it ?? "").match(/^(\d*)-(\d*)$/);
  const sort = (SORTS as readonly string[]).includes(query.sort ?? "") ? (query.sort as SortKey) : defaultSort;
  return {
    kind,
    outcomes: OUTCOMES.filter((o) => outcomes.includes(o)),
    door: query.door === "1",
    zombies: [...new Set(zombies)].sort((a, b) => a - b),
    itMin: range ? int(range[1]) : null,
    itMax: range ? int(range[2]) : null,
    q: query.q ?? "",
    sort,
  };
}

/** The query of some filters: only what differs from "no filter" (and from `defaultSort`). */
export function filtersToQuery(f: EpisodeFilters, defaultSort: SortKey = "newest"): Query {
  const q: Query = {};
  if (f.kind !== "all") q.kind = f.kind;
  if (f.outcomes.length > 0) q.outcome = f.outcomes.join(",");
  if (f.door) q.door = "1";
  if (f.zombies.length > 0) q.z = f.zombies.join(",");
  if (f.itMin !== null || f.itMax !== null) q.it = `${f.itMin ?? ""}-${f.itMax ?? ""}`;
  if (f.q.trim() !== "") q.q = f.q.trim();
  if (f.sort !== defaultSort) q.sort = f.sort;
  return q;
}

/** Whether anything narrows the list (sorting does not). */
export function hasFilters(f: EpisodeFilters): boolean {
  return f.kind !== "all" || f.outcomes.length > 0 || f.door || f.zombies.length > 0 || f.itMin !== null || f.itMax !== null || f.q.trim() !== "";
}

/** A replay with what the browser derives from it. */
export interface Entry {
  r: ReplaySummary;
  kind: EpisodeKind;
  outcome: OutcomeName | null;
  /** Known for door and flag episodes only (the `-zN-` segment of the id). */
  zombies: number | null;
  /** Training iteration: its own for a periodic episode; for the others the iteration of the
   * last periodic episode recorded before them (`null` when there is none). */
  iteration: number | null;
  /** Episode length in seconds. */
  duration: number;
  /** Row label. */
  label: string;
  /** Lower-case text the search matches. */
  text: string;
}

/** Short row label: `it 2425 #1`, `h0015-z0012 #81` (door), `flag #77`, or the id. */
export function entryLabel(r: ReplaySummary, kind: EpisodeKind): string {
  const name = episodeName(r);
  if (kind === "train") return `it ${r.episode} #${episodeIndex(r.id) ?? 0}`;
  if (kind === "door") {
    const m = name.match(/^door-(.+)-z\d+-(\d+)$/);
    return m ? `${m[1]} #${m[2]}` : name;
  }
  if (kind === "flag") {
    const m = name.match(/^flag-(?:(.+)-)?z\d+-(\d+)$/);
    return m ? `${m[1] ? `${m[1]} ` : "flag "}#${m[2]}` : name;
  }
  return r.id;
}

/** Derives the entries of a list of replays (any order in, same order out). */
export function annotate(replays: readonly ReplaySummary[]): Entry[] {
  const entries = replays.map((r): Entry => {
    const kind = episodeKind(r);
    return {
      r,
      kind,
      outcome: outcomeName(r.outcome),
      zombies: episodeZombies(r.id),
      iteration: kind === "train" ? r.episode : null,
      duration: r.length * DECISION_DT_S,
      label: entryLabel(r, kind),
      text: [r.id, r.human_model ?? r.human, r.zombie_model ?? r.zombies, r.outcome].join(" ").toLowerCase(),
    };
  });
  // Slot door and flag episodes under the periodic episode that precedes them in time.
  const chrono = [...entries].sort((a, b) => a.r.created_at - b.r.created_at || Number(b.kind === "train") - Number(a.kind === "train"));
  let current: number | null = null;
  for (const e of chrono) {
    if (e.kind === "train") current = e.iteration;
    else e.iteration = current;
  }
  return entries;
}

type Facet = "kind" | "outcome" | "door" | "zombies" | "it" | "q";

function passes(e: Entry, f: EpisodeFilters, skip?: Facet): boolean {
  if (skip !== "kind" && f.kind !== "all" && e.kind !== f.kind) return false;
  if (skip !== "outcome" && f.outcomes.length > 0 && (e.outcome === null || !f.outcomes.includes(e.outcome))) return false;
  if (skip !== "door" && f.door && e.r.door_closes <= 0) return false;
  if (skip !== "zombies" && f.zombies.length > 0 && (e.zombies === null || !f.zombies.includes(e.zombies))) return false;
  if (skip !== "it" && (f.itMin !== null || f.itMax !== null)) {
    if (e.iteration === null) return false;
    if (f.itMin !== null && e.iteration < f.itMin) return false;
    if (f.itMax !== null && e.iteration > f.itMax) return false;
  }
  if (skip !== "q") {
    for (const word of f.q.toLowerCase().split(/\s+/)) {
      if (word !== "" && !e.text.includes(word)) return false;
    }
  }
  return true;
}

/** The entries that pass every filter (AND). */
export function applyFilters(entries: readonly Entry[], f: EpisodeFilters): Entry[] {
  return entries.filter((e) => passes(e, f));
}

export interface FacetCounts {
  kind: Record<KindFilter, number>;
  outcome: Record<OutcomeName, number>;
  door: number;
  /** Zombie counts present in the data, ascending, with their counts. */
  zombies: [number, number][];
}

/** How many entries each chip would show, given the other filters. */
export function facetCounts(entries: readonly Entry[], f: EpisodeFilters): FacetCounts {
  const kind: Record<KindFilter, number> = { all: 0, train: 0, door: 0, flag: 0 };
  const outcome: Record<OutcomeName, number> = { caught: 0, starved: 0, survived: 0 };
  let door = 0;
  const zombies = new Map<number, number>();
  for (const e of entries) {
    if (e.zombies !== null && !zombies.has(e.zombies)) zombies.set(e.zombies, 0);
    if (passes(e, f, "kind")) {
      kind.all += 1;
      if (e.kind !== "other") kind[e.kind] += 1;
    }
    if (e.outcome !== null && passes(e, f, "outcome")) outcome[e.outcome] += 1;
    if (e.r.door_closes > 0 && passes(e, f, "door")) door += 1;
    if (e.zombies !== null && passes(e, f, "zombies")) zombies.set(e.zombies, (zombies.get(e.zombies) ?? 0) + 1);
  }
  return { kind, outcome, door, zombies: [...zombies].sort((a, b) => a[0] - b[0]) };
}

/** Smallest and largest iteration of the periodic episodes, or `null` without any. */
export function iterationBounds(entries: readonly Entry[]): [number, number] | null {
  let lo = Infinity;
  let hi = -Infinity;
  for (const e of entries) {
    if (e.kind !== "train" || e.iteration === null) continue;
    lo = Math.min(lo, e.iteration);
    hi = Math.max(hi, e.iteration);
  }
  return lo <= hi ? [lo, hi] : null;
}

const byId = (a: Entry, b: Entry): number => a.r.id.localeCompare(b.r.id, undefined, { numeric: true });

function chronological(a: Entry, b: Entry): number {
  return a.r.created_at - b.r.created_at || a.r.episode - b.r.episode || byId(a, b);
}

/** A sorted copy of the entries. */
export function sortEntries(entries: readonly Entry[], sort: SortKey): Entry[] {
  const out = [...entries];
  switch (sort) {
    case "oldest":
      return out.sort(chronological);
    case "newest":
      return out.sort((a, b) => chronological(b, a));
    case "longest":
      return out.sort((a, b) => b.r.length - a.r.length || chronological(b, a));
    case "shortest":
      return out.sort((a, b) => a.r.length - b.r.length || chronological(b, a));
  }
}

export type Row = { type: "group"; label: string; count: number } | { type: "item"; entry: Entry };

export type Grouping = "iteration" | "match" | "none";

/** How a list is grouped: a run's episodes by iteration (only with Kind = All), standalone
 * replays by match; never when sorted by length. */
export function groupingOf(mode: "run" | "standalone", f: EpisodeFilters): Grouping {
  if (f.sort === "longest" || f.sort === "shortest") return "none";
  if (mode === "standalone") return "match";
  return f.kind === "all" ? "iteration" : "none";
}

/**
 * The rows of the list: filtered, sorted and, when grouped, with a header row before each
 * group. Grouping by match keeps a match's replays together, the groups ordered by their
 * newest (or oldest) replay.
 */
export function buildRows(entries: readonly Entry[], f: EpisodeFilters, grouping: Grouping): Row[] {
  const sorted = sortEntries(applyFilters(entries, f), f.sort);
  if (grouping === "none") return sorted.map((entry) => ({ type: "item", entry }));
  const key = (e: Entry): string =>
    grouping === "match" ? e.r.match_id : e.iteration === null ? "" : String(e.iteration);
  const label = (e: Entry): string =>
    grouping === "match" ? e.r.match_id : e.iteration === null ? "Before the first iteration" : `it ${e.iteration}`;
  const groups = new Map<string, Entry[]>();
  const order: string[] = [];
  let last: string | null = null;
  for (const e of sorted) {
    // By match: one group per match wherever its replays fall. By iteration: consecutive runs
    // (a resumed run can record an iteration twice; they stay apart in time).
    const k: string = grouping === "match" ? key(e) : key(e) === last ? order[order.length - 1] : `${order.length}:${key(e)}`;
    last = key(e);
    const list = groups.get(k);
    if (list) list.push(e);
    else {
      groups.set(k, [e]);
      order.push(k);
    }
  }
  const rows: Row[] = [];
  for (const k of order) {
    const list = groups.get(k) as Entry[];
    rows.push({ type: "group", label: label(list[0]), count: list.length });
    for (const entry of list) rows.push({ type: "item", entry });
  }
  return rows;
}

/** Ids of the item rows, in list order (what "next / previous episode" walks). */
export function rowIds(rows: readonly Row[]): string[] {
  const ids: string[] = [];
  for (const row of rows) if (row.type === "item") ids.push(row.entry.r.id);
  return ids;
}

/** The id `delta` items after (`+1`) or before (`-1`) `current`; `null` at the ends. With no
 * current item, "next" is the first one. */
export function neighbour(ids: readonly string[], current: string | null, delta: 1 | -1): string | null {
  const i = current === null ? -1 : ids.indexOf(current);
  if (i < 0) return delta === 1 ? (ids[0] ?? null) : null;
  return ids[i + delta] ?? null;
}

// Classification of replays by their id (pure). A training run's episodes are the replays whose
// `match_id` is the run id: the trainer's periodic `-itNNNNNN-eK`, the arena's `-door-...` and
// the trajectory analysis' `-flag-...`.

import type { ReplaySummary } from "./types";

export type EpisodeKind = "train" | "door" | "flag" | "other";
export type OutcomeName = "survived" | "caught" | "starved";

type ReplayRef = Pick<ReplaySummary, "id" | "match_id">;

/** The id without its run prefix: `it002450-e1`, `door-h0014-z0013-z8-100`, `flag-z8-77`.
 * (The arena truncates long run ids in the prefix, so the suffix pattern decides first.) */
export function episodeName(r: ReplayRef): string {
  const m = r.id.match(/-(it\d+-e\d+|(?:door|flag)-.*)$/);
  if (m) return m[1];
  return r.id.startsWith(`${r.match_id}-`) ? r.id.slice(r.match_id.length + 1) : r.id;
}

export function episodeKind(r: ReplayRef): EpisodeKind {
  const name = episodeName(r);
  if (/^it\d+-e\d+$/.test(name)) return "train";
  if (name.startsWith("door-")) return "door";
  if (name.startsWith("flag-")) return "flag";
  return "other";
}

/** Index `K` of a periodic episode `-itNNNNNN-eK`. */
export function episodeIndex(id: string): number | null {
  const m = id.match(/-e(\d+)$/);
  return m ? Number(m[1]) : null;
}

/** Zombie count of a door or flag episode (the `-zN-` segment before the env index). */
export function episodeZombies(id: string): number | null {
  const m = id.match(/-z(\d+)-\d+$/);
  return m ? Number(m[1]) : null;
}

/** `truncated` (the human outlived the episode) reads as "survived". */
export function outcomeName(outcome: string): OutcomeName | null {
  if (outcome === "truncated" || outcome === "survived") return "survived";
  if (outcome === "caught" || outcome === "starved") return outcome;
  return null;
}

/** Short label of an episode inside its run: `it 2425 #1` or the id's own suffix. */
export function episodeLabel(r: Pick<ReplaySummary, "id" | "match_id" | "episode">): string {
  if (episodeKind(r) === "train") return `it ${r.episode} #${episodeIndex(r.id) ?? 0}`;
  return episodeName(r);
}

export interface EpisodeCounts {
  total: number;
  train: number;
  door: number;
  flag: number;
  other: number;
}

export function countEpisodes(list: readonly ReplayRef[]): EpisodeCounts {
  const c: EpisodeCounts = { total: list.length, train: 0, door: 0, flag: 0, other: 0 };
  for (const r of list) c[episodeKind(r)] += 1;
  return c;
}

/** Splits replays into those recorded under a run and the standalone ones. */
/** Door episodes of one cross-play pair: the arena names them
 * `<run>-door-<human>-<zombies>-zN-<env>` with both ids cut to 10 characters. */
export function pairEpisodes<T extends ReplayRef>(replays: readonly T[], human: string, zombie: string): T[] {
  const tag = `-door-${human.slice(0, 10)}-${zombie.slice(0, 10)}-z`;
  return replays.filter((r) => r.id.includes(tag));
}

export function splitReplays<T extends ReplayRef>(
  replays: readonly T[],
  runIds: ReadonlySet<string>,
): { byRun: Map<string, T[]>; standalone: T[] } {
  const byRun = new Map<string, T[]>();
  const standalone: T[] = [];
  for (const r of replays) {
    if (!runIds.has(r.match_id)) {
      standalone.push(r);
      continue;
    }
    const list = byRun.get(r.match_id);
    if (list) list.push(r);
    else byRun.set(r.match_id, [r]);
  }
  return { byRun, standalone };
}

/**
 * Seeds of the replays exactly as the server wrote them, by replay id. Seeds are 64-bit and
 * `JSON.parse` rounds them past 2^53, so they are read from the list's raw text (`id` comes
 * before `seed` in each object).
 */
export function exactSeeds(json: string): Map<string, string> {
  const seeds = new Map<string, string>();
  for (const m of json.matchAll(/"id":"([^"\\]*)"[^{}]*?"seed":(\d+)/g)) seeds.set(m[1], m[2]);
  return seeds;
}

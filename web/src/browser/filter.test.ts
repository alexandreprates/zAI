import { describe, expect, it } from "vitest";

import type { ReplaySummary } from "../types";
import {
  annotate,
  applyFilters,
  buildRows,
  facetCounts,
  filtersFromQuery,
  filtersToQuery,
  groupingOf,
  hasFilters,
  iterationBounds,
  neighbour,
  NO_FILTERS,
  rowIds,
  sortEntries,
  type EpisodeFilters,
} from "./filter";

const RUN = "league-x";

function replay(id: string, over: Partial<ReplaySummary> = {}): ReplaySummary {
  return {
    id,
    match_id: RUN,
    episode: 0,
    created_at: 0,
    seed: 1,
    human: "policy",
    zombies: "policy",
    outcome: "caught",
    length: 100,
    door_closes: 0,
    ...over,
  };
}

const train = (it: number, k: number, at: number, over: Partial<ReplaySummary> = {}): ReplaySummary =>
  replay(`${RUN}-it${String(it).padStart(6, "0")}-e${k}`, { episode: it, created_at: at, ...over });

const REPLAYS: ReplaySummary[] = [
  train(100, 0, 1000, { outcome: "caught", length: 200 }),
  train(100, 1, 1000, { outcome: "truncated", length: 600 }),
  replay(`${RUN}-door-h0001-z0001-z8-3`, { created_at: 1500, door_closes: 2, outcome: "starved", length: 360 }),
  train(200, 0, 2000, { outcome: "starved", length: 361, door_closes: 1 }),
  train(200, 1, 2000, { outcome: "caught", length: 50 }),
  replay(`${RUN}-flag-z12-77`, { created_at: 2500, outcome: "truncated", length: 600 }),
  replay(`${RUN}-door-h0002-zombie-scr-z12-9`, { created_at: 2600, door_closes: 1, outcome: "caught", length: 90 }),
];

const entries = annotate(REPLAYS);
const filters = (over: Partial<EpisodeFilters>): EpisodeFilters => ({ ...NO_FILTERS, ...over });
const labels = (list: { label: string }[]): string[] => list.map((e) => e.label);

describe("annotate", () => {
  it("derives kind, outcome, zombie count, duration and label", () => {
    expect(entries.map((e) => e.kind)).toEqual(["train", "train", "door", "train", "train", "flag", "door"]);
    expect(entries.map((e) => e.outcome)).toEqual(["caught", "survived", "starved", "starved", "caught", "survived", "caught"]);
    expect(entries.map((e) => e.zombies)).toEqual([null, null, 8, null, null, 12, 12]);
    expect(entries[1].duration).toBe(300);
    expect(labels(entries)).toEqual(["it 100 #0", "it 100 #1", "h0001-z0001 #3", "it 200 #0", "it 200 #1", "flag #77", "h0002-zombie-scr #9"]);
  });

  it("slots door and flag episodes under the preceding periodic iteration", () => {
    expect(entries.map((e) => e.iteration)).toEqual([100, 100, 100, 200, 200, 200, 200]);
    const early = annotate([replay(`${RUN}-flag-z8-1`, { created_at: 5 }), train(7, 0, 10)]);
    expect(early.map((e) => e.iteration)).toEqual([null, 7]);
  });
});

describe("query round trip", () => {
  it("reads and writes the filter keys", () => {
    const f = filtersFromQuery({ kind: "door", outcome: "survived,caught,bogus", door: "1", z: "12,8,x", it: "100-", q: "h0001", sort: "longest", t: "40" });
    expect(f).toEqual({ kind: "door", outcomes: ["caught", "survived"], door: true, zombies: [8, 12], itMin: 100, itMax: null, q: "h0001", sort: "longest" });
    expect(filtersToQuery(f)).toEqual({ kind: "door", outcome: "caught,survived", door: "1", z: "8,12", it: "100-", q: "h0001", sort: "longest" });
  });

  it("omits defaults and ignores unknown values", () => {
    expect(filtersToQuery(NO_FILTERS)).toEqual({});
    expect(filtersFromQuery({ kind: "nope", it: "abc", sort: "zzz" })).toEqual(NO_FILTERS);
    expect(filtersFromQuery({}, "oldest").sort).toBe("oldest");
    expect(filtersToQuery(filters({ sort: "oldest" }), "oldest")).toEqual({});
    expect(hasFilters(NO_FILTERS)).toBe(false);
    expect(hasFilters(filters({ sort: "longest" }))).toBe(false);
    expect(hasFilters(filters({ door: true }))).toBe(true);
  });
});

describe("filters", () => {
  it("combines with AND", () => {
    expect(labels(applyFilters(entries, filters({ kind: "train" })))).toHaveLength(4);
    expect(labels(applyFilters(entries, filters({ kind: "train", outcomes: ["caught"] })))).toEqual(["it 100 #0", "it 200 #1"]);
    expect(labels(applyFilters(entries, filters({ door: true })))).toEqual(["h0001-z0001 #3", "it 200 #0", "h0002-zombie-scr #9"]);
    expect(labels(applyFilters(entries, filters({ zombies: [12] })))).toEqual(["flag #77", "h0002-zombie-scr #9"]);
    expect(labels(applyFilters(entries, filters({ outcomes: ["starved", "survived"], door: true })))).toEqual(["h0001-z0001 #3", "it 200 #0"]);
  });

  it("filters by iteration range, using the slotted iteration", () => {
    expect(labels(applyFilters(entries, filters({ itMin: 150 })))).toEqual(["it 200 #0", "it 200 #1", "flag #77", "h0002-zombie-scr #9"]);
    expect(labels(applyFilters(entries, filters({ itMax: 100 })))).toEqual(["it 100 #0", "it 100 #1", "h0001-z0001 #3"]);
    expect(iterationBounds(entries)).toEqual([100, 200]);
    expect(iterationBounds(annotate([replay("m1-ep0", { match_id: "m1" })]))).toBeNull();
  });

  it("searches id and models, every word", () => {
    const standalone = annotate([
      replay("m1-ep0", { match_id: "m1", human_model: "human-s0-gpu1" }),
      replay("m2-ep0", { match_id: "m2", zombie_model: "zombie-crowd" }),
    ]);
    expect(applyFilters(standalone, filters({ q: "GPU1" })).map((e) => e.r.id)).toEqual(["m1-ep0"]);
    expect(applyFilters(standalone, filters({ q: "m2 crowd" })).map((e) => e.r.id)).toEqual(["m2-ep0"]);
    expect(applyFilters(standalone, filters({ q: "m1 crowd" }))).toEqual([]);
  });

  it("counts each chip given the other filters", () => {
    const c = facetCounts(entries, filters({ kind: "train", outcomes: ["caught"] }));
    expect(c.kind).toEqual({ all: 3, train: 2, door: 1, flag: 0 });
    expect(c.outcome).toEqual({ caught: 2, starved: 1, survived: 1 });
    expect(c.door).toBe(0);
    expect(c.zombies).toEqual([
      [8, 0],
      [12, 0],
    ]);
    expect(facetCounts(entries, NO_FILTERS).zombies).toEqual([
      [8, 1],
      [12, 2],
    ]);
  });
});

describe("sorting and rows", () => {
  it("sorts by time and by length", () => {
    expect(labels(sortEntries(entries, "oldest"))[0]).toBe("it 100 #0");
    expect(labels(sortEntries(entries, "newest")).slice(0, 3)).toEqual(["h0002-zombie-scr #9", "flag #77", "it 200 #1"]);
    expect(labels(sortEntries(entries, "longest")).slice(0, 3)).toEqual(["flag #77", "it 100 #1", "it 200 #0"]);
    expect(labels(sortEntries(entries, "shortest"))[0]).toBe("it 200 #1");
  });

  it("groups a run's episodes by iteration when Kind is All", () => {
    expect(groupingOf("run", NO_FILTERS)).toBe("iteration");
    expect(groupingOf("run", filters({ kind: "door" }))).toBe("none");
    expect(groupingOf("run", filters({ sort: "longest" }))).toBe("none");
    expect(groupingOf("standalone", NO_FILTERS)).toBe("match");
    const rows = buildRows(entries, NO_FILTERS, "iteration");
    expect(rows.map((r) => (r.type === "group" ? `[${r.label} ${r.count}]` : r.entry.label))).toEqual([
      "[it 200 4]",
      "h0002-zombie-scr #9",
      "flag #77",
      "it 200 #1",
      "it 200 #0",
      "[it 100 3]",
      "h0001-z0001 #3",
      "it 100 #1",
      "it 100 #0",
    ]);
    expect(rowIds(rows)).toHaveLength(7);
  });

  it("returns flat rows without grouping", () => {
    const rows = buildRows(entries, filters({ kind: "door" }), "none");
    expect(rows.every((r) => r.type === "item")).toBe(true);
    expect(rows).toHaveLength(2);
  });

  it("groups standalone replays by match, newest match first", () => {
    const standalone = annotate([
      replay("a-ep0", { match_id: "a", created_at: 10, episode: 0 }),
      replay("b-ep0", { match_id: "b", created_at: 20, episode: 0 }),
      replay("a-ep1", { match_id: "a", created_at: 30, episode: 1 }),
    ]);
    const rows = buildRows(standalone, NO_FILTERS, "match");
    expect(rows.map((r) => (r.type === "group" ? `[${r.label} ${r.count}]` : r.entry.r.id))).toEqual(["[a 2]", "a-ep1", "a-ep0", "[b 1]", "b-ep0"]);
  });

  it("walks to the next and previous item", () => {
    const ids = ["a", "b", "c"];
    expect(neighbour(ids, "a", 1)).toBe("b");
    expect(neighbour(ids, "c", 1)).toBeNull();
    expect(neighbour(ids, "a", -1)).toBeNull();
    expect(neighbour(ids, null, 1)).toBe("a");
    expect(neighbour(ids, "gone", -1)).toBeNull();
    expect(neighbour([], null, 1)).toBeNull();
  });
});

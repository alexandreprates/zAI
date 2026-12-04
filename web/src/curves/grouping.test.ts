import { describe, expect, it } from "vitest";

import { groupCharts, matchesQuery, type ChartDef, type KeyRef, type SectionDef } from "./grouping";

const keys = (model: string, ...list: string[]): KeyRef[] => list.map((key) => ({ model, key }));

// A cut of the keys a league run logs (league-m6-stage1-seed1).
const LEAGUE: KeyRef[] = [
  ...keys(
    "arena",
    "anchor/baseline_caught",
    "anchor/caught",
    "anchor/caught_hi",
    "anchor/caught_lo",
    "anchor/caught_z8",
    "anchor/caught_z12",
    "anchor/caught_z16",
    "elo/baseline_human",
    "elo/human",
    "elo/human_hi",
    "elo/human_lo",
    "elo/zombie",
    "elo/zombie_hi",
    "elo/zombie_lo",
    "xplay/human_score_vs_old",
    "xplay/zombie_score_vs_old",
    "tactics/human/baseline_length_caught_median_s",
    "tactics/human/baseline_length_caught_p10_s",
    "tactics/human/baseline_length_caught_p90_s",
    "tactics/human/length_caught_median_s",
    "tactics/human/length_caught_p10_s",
    "tactics/human/length_caught_p90_s",
    "tactics/human/door_closes_per_min",
    "tactics/human/baseline_door_closes_per_min",
    "tactics/zombie/encircled_fraction",
  ),
  ...keys(
    "human",
    "anchor/caught",
    "anchor/human_caught",
    "episode/caught",
    "gate/balance",
    "gate/forgetting_human",
    "gate/forgetting_zombie",
    "gate/passed",
    "league/frozen_frac_human",
    "league/stage",
    "perf/steps_per_s",
    "pool/size",
    "tactics_train/human/door_closes_per_min",
    "tactics_train/human/length_caught_median_s",
    "tactics_train/human/length_caught_p10_s",
    "tactics_train/human/length_caught_p90_s",
    "tactics_train/zombie/encircled_fraction",
    "train/entropy",
  ),
  ...keys("zombie", "episode/caught", "league/frozen_frac_zombie", "pool/size", "train/entropy", "train/nearest_zombie_m"),
];

function chart(sections: SectionDef[], id: string): ChartDef {
  const found = sections.flatMap((s) => s.charts).find((c) => c.id === id);
  if (!found) throw new Error(`no chart ${id}: ${sections.flatMap((s) => s.charts.map((c) => c.id)).join(", ")}`);
  return found;
}

describe("groupCharts", () => {
  const sections = groupCharts(LEAGUE);

  it("orders sections by the fixed list, tactics split by side", () => {
    expect(sections.map((s) => s.id)).toEqual([
      "gate",
      "anchor",
      "elo",
      "xplay",
      "episode",
      "league",
      "pool",
      "tactics/human",
      "tactics/zombie",
      "train",
      "perf",
    ]);
    expect(sections.find((s) => s.id === "tactics/human")?.label).toBe("Tactics: human");
  });

  it("puts unknown sections last, alphabetically", () => {
    const s = groupCharts(keys("human", "zeta/a", "train/x", "alpha/b", "loose"));
    expect(s.map((x) => x.id)).toEqual(["train", "alpha", "other", "zeta"]);
  });

  it("shares a chart between the models that log the same key", () => {
    const c = chart(sections, "episode/caught");
    expect(c.series.map((s) => [s.label, s.entity, s.line])).toEqual([
      ["human", "human", "human:episode/caught"],
      ["zombie", "zombie", "zombie:episode/caught"],
    ]);
    expect(c.title).toBe("caught");
    expect(c.group).toBe("episode");
  });

  it("pairs _lo / _hi as the band of their series and baseline_ as a baseline", () => {
    const c = chart(sections, "anchor/caught");
    const arena = c.series.find((s) => s.model === "arena" && !s.baseline);
    expect(arena).toMatchObject({ line: "arena:anchor/caught", lo: "arena:anchor/caught_lo", hi: "arena:anchor/caught_hi", band: "ci" });
    const base = c.series.find((s) => s.baseline);
    expect(base).toMatchObject({ label: "baseline", line: "arena:anchor/baseline_caught", smooth: false });
    // Baselines come last; the human model's own `anchor/caught` is a separate series.
    expect(c.series.map((s) => s.label)).toEqual(["human", "arena", "baseline"]);
  });

  it("keeps a side-named key apart when it has no counterpart", () => {
    expect(chart(sections, "anchor/human_caught").series).toHaveLength(1);
  });

  it("merges human / zombie keys of one quantity", () => {
    const elo = chart(sections, "elo");
    expect(elo.title).toBe("elo");
    expect(elo.series.map((s) => [s.label, s.entity, s.baseline, s.lo !== null])).toEqual([
      ["human", "human", false, true],
      ["zombie", "zombie", false, true],
      ["baseline", "human", true, false],
    ]);
    expect(chart(sections, "xplay/score_vs_old").series.map((s) => s.entity)).toEqual(["human", "zombie"]);
    expect(chart(sections, "gate/forgetting").series.map((s) => s.entity)).toEqual(["human", "zombie"]);
    // Logged by two different models with the side in the key.
    expect(chart(sections, "league/frozen_frac").series.map((s) => [s.entity, s.model])).toEqual([
      ["human", "human"],
      ["zombie", "zombie"],
    ]);
  });

  it("collects _zN on one chart, ordered by count", () => {
    const c = chart(sections, "anchor/caught@z");
    expect(c.title).toBe("caught by zombie count");
    expect(c.series.map((s) => [s.label, s.zombies])).toEqual([
      ["z8", 8],
      ["z12", 12],
      ["z16", 16],
    ]);
  });

  it("merges arena and train tactics and turns percentiles into a band", () => {
    const c = chart(sections, "tactics/human/length_caught_s");
    expect(c.section).toBe("tactics/human");
    expect(c.unit).toBe("s");
    expect(c.series.map((s) => [s.label, s.entity, s.band, s.baseline])).toEqual([
      ["train", "human", "pct", false],
      ["arena", "arena", "pct", false],
      ["baseline", "arena", "pct", true],
    ]);
    const train = c.series[0];
    expect(train).toMatchObject({
      line: "human:tactics_train/human/length_caught_median_s",
      lo: "human:tactics_train/human/length_caught_p10_s",
      hi: "human:tactics_train/human/length_caught_p90_s",
    });
    // The zombies' training tactics are logged by the human model but are about the zombies.
    expect(chart(sections, "tactics/zombie/encircled_fraction").series.map((s) => [s.label, s.entity])).toEqual([
      ["train", "zombie"],
      ["arena", "arena"],
    ]);
  });

  it("never smooths gate, stage or baseline series", () => {
    expect(chart(sections, "gate/balance").series[0].smooth).toBe(false);
    expect(chart(sections, "league/stage").series[0].smooth).toBe(false);
    expect(chart(sections, "train/entropy").series.every((s) => s.smooth)).toBe(true);
  });

  it("lists every raw key once", () => {
    const raw = sections.flatMap((s) => s.charts.flatMap((c) => c.raw));
    expect(raw).toHaveLength(LEAGUE.length);
    expect(new Set(raw).size).toBe(LEAGUE.length);
  });

  it("groups a single-side run's eval keys", () => {
    const s = groupCharts(keys("zombie", "eval/baseline_caught", "eval/baseline_caught_hi", "eval/caught", "eval/caught_hi", "eval/caught_lo", "eval/caught_z2", "eval/caught_z3"));
    expect(s.flatMap((x) => x.charts.map((c) => c.id))).toEqual(["eval/caught", "eval/caught@z"]);
    expect(chart(s, "eval/caught").series.map((x) => [x.label, x.band, x.lo, x.hi])).toEqual([
      ["zombie", "ci", "zombie:eval/caught_lo", "zombie:eval/caught_hi"],
      ["baseline", "ci", null, "zombie:eval/baseline_caught_hi"],
    ]);
  });
});

describe("matchesQuery", () => {
  const sections = groupCharts(LEAGUE);

  it("matches every term as a substring of the chart's keys", () => {
    const c = chart(sections, "tactics/human/door_closes_per_min");
    expect(matchesQuery(c, "")).toBe(true);
    expect(matchesQuery(c, "door")).toBe(true);
    expect(matchesQuery(c, "TACTICS door")).toBe(true);
    expect(matchesQuery(c, "tactics_train")).toBe(true);
    expect(matchesQuery(c, "door zombie")).toBe(false);
  });
});

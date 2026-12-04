import { describe, expect, it } from "vitest";

import { groupCharts } from "./curves/grouping";
import { chartStyles, rampColor, BASELINE, HUMAN, ZOMBIE, ARENA } from "./curves/palette";
import { orderIds, scoreColor, shortId, tacticRows } from "./league_util";
import type { ArenaEntry } from "./types";

describe("league helpers", () => {
  it("shortens cross-play headers", () => {
    expect(shortId("h0014")).toBe("h0014");
    expect(shortId("zombie-scripted")).toBe("scr");
    expect(shortId("human-random")).toBe("rnd");
    expect(shortId("human-s0_small-final")).toBe("s0_small·fin");
  });

  it("colours scores on a diverging scale", () => {
    expect(scoreColor(0)).toBe("#86ab2c");
    expect(scoreColor(0.5)).toBe("#2b3431");
    expect(scoreColor(1)).toBe("#5b9df0");
    expect(scoreColor(7)).toBe("#5b9df0");
    expect(scoreColor(0.25)).not.toBe(scoreColor(0.75));
  });

  it("orders entries by training steps", () => {
    const e = (id: string, steps: number): [string, ArenaEntry] => [id, { id, side: "human", source: "", steps, elo: 0, elo_lo: 0, elo_hi: 0 }];
    const entries = new Map([e("h0002", 20), e("h0010", 100), e("human-scripted", 0), e("human-random", 0)]);
    expect(orderIds(["h0010", "human-scripted", "h0002", "human-random", "h0010"], entries)).toEqual(["human-random", "human-scripted", "h0002", "h0010"]);
  });

  it("builds tactic rows with the delta to the baseline", () => {
    const rows = tacticRows({
      latest: { "zombie/time_to_catch_s": 100, "human/eaten_per_episode": 2.5, "human/only_latest": 1 },
      baseline: { "zombie/time_to_catch_s": 128, "human/eaten_per_episode": 2 },
    });
    expect(rows.map((r) => [r.side, r.name, r.learned, r.baseline, r.delta, r.reference])).toEqual([
      ["human", "eaten_per_episode", 2.5, 2, 0.5, null],
      ["human", "only_latest", 1, null, null, null],
      ["zombie", "time_to_catch_s", 100, 128, -28, null],
    ]);
  });
});

describe("chart colours", () => {
  it("gives sides their hue, baselines the neutral dash", () => {
    const [section] = groupCharts([
      { model: "human", key: "episode/caught" },
      { model: "zombie", key: "episode/caught" },
      { model: "arena", key: "episode/caught" },
      { model: "human", key: "episode/baseline_caught" },
    ]);
    const def = section.charts[0];
    const styles = chartStyles(def);
    expect(def.series.map((s) => styles.get(s.id)?.color)).toEqual([HUMAN, ZOMBIE, ARENA, BASELINE]);
    expect(styles.get(def.series[3].id)?.dash).toEqual([6, 4]);
  });

  it("never repeats a colour for two series of one entity", () => {
    const [section] = groupCharts([
      { model: "human", key: "train/a" },
      { model: "other", key: "train/a" },
      { model: "another", key: "train/a" },
    ]);
    const colors = [...chartStyles(section.charts[0]).values()].map((s) => s.color);
    expect(new Set(colors).size).toBe(3);
  });

  it("ramps zombie counts light to dark, the same on every chart", () => {
    expect(rampColor("zombie", 2)).toBe("#c5dd7a");
    expect(rampColor("zombie", 9)).toBe("#86ab2c");
    expect(rampColor("zombie", 16)).toBe("#5a7a14");
    expect(rampColor("human", 64)).toBe("#2f6fc4");
    expect(rampColor("human", 8)).not.toBe(rampColor("human", 12));
  });
});

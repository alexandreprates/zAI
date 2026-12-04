import { describe, expect, it } from "vitest";

import { gateSummary } from "./curves/gates";
import { appendPoint, buildMetrics, ensureClock, lastPoint, rawId, stepAtTime } from "./metrics";
import type { MetricPoint } from "./types";

const p = (model: string, key: string, step: number, wall_time: number, value: number): MetricPoint => ({ model, key, step, wall_time, value });

describe("buildMetrics", () => {
  const m = buildMetrics("run", [
    p("arena", "elo/human", 100, 1050, 1200),
    p("human", "train/lr", 10, 1000, 0.1),
    p("human", "train/lr", 30, 1020, 0.3),
    p("human", "train/lr", 20, 1010, 0.2), // out of order
    p("human", "train/lr", 30, 1021, 0.33), // repeated step: the later point wins
    p("zombie", "train/lr", 10, 1001, 0.5),
  ]);

  it("splits points into series sorted by step", () => {
    expect([...m.series.keys()].sort()).toEqual(["arena:elo/human", "human:train/lr", "zombie:train/lr"]);
    const s = m.series.get(rawId("human", "train/lr"));
    expect(s?.steps).toEqual([10, 20, 30]);
    expect(s?.values).toEqual([0.1, 0.2, 0.33]);
    expect(s?.walls).toEqual([1000, 1010, 1021]);
    expect(m.minWall).toBe(1000);
  });

  it("builds the clock from the human model", () => {
    expect(m.clockSource).toBe("human:train/lr");
    expect(m.clock).toEqual({ walls: [1000, 1010, 1021], steps: [10, 20, 30] });
  });

  it("skips non-finite values", () => {
    const n = buildMetrics("run", [p("human", "a/b", 1, 1, Number.NaN), { ...p("human", "a/b", 2, 2, 0), value: null as unknown as number }]);
    expect(n.series.size).toBe(0);
  });
});

describe("appendPoint", () => {
  it("reports new series and extends the clock", () => {
    const m = buildMetrics("run", [p("human", "train/lr", 10, 1000, 0.1)]);
    expect(appendPoint(m, "human", "train/lr", 20, 1010, 0.2)).toBe(false);
    expect(appendPoint(m, "human", "train/new", 20, 1010, 1)).toBe(true);
    expect(m.clock.steps).toEqual([10, 20]);
    expect(lastPoint(m, "human", "train/lr")).toEqual({ step: 20, value: 0.2 });
    expect(lastPoint(m, "human", "nope")).toBeNull();
  });

  it("builds a clock for a run that was empty when loaded", () => {
    const m = buildMetrics("run", []);
    expect(m.clockSource).toBeNull();
    appendPoint(m, "zombie", "train/lr", 5, 2000, 1);
    ensureClock(m);
    expect(m.clockSource).toBe("zombie:train/lr");
    expect(stepAtTime(m.clock, 2001)).toBe(5);
  });
});

describe("stepAtTime", () => {
  const clock = { walls: [1000, 1010, 1020], steps: [10, 20, 30] };

  it("is the step of the last point at or before the time", () => {
    expect(stepAtTime(clock, 999)).toBeNull();
    expect(stepAtTime(clock, 1000)).toBe(10);
    expect(stepAtTime(clock, 1015)).toBe(20);
    expect(stepAtTime(clock, 5000)).toBe(30);
    expect(stepAtTime({ walls: [], steps: [] }, 5)).toBeNull();
  });
});

describe("gateSummary", () => {
  it("is null without gate metrics", () => {
    expect(gateSummary(buildMetrics("run", [p("human", "train/lr", 1, 1, 1)]))).toBeNull();
  });

  it("reads the latest margins; a lagging condition fails without a value", () => {
    const m = buildMetrics("run", [
      p("human", "gate/balance", 100, 1, -0.2),
      p("human", "gate/balance", 200, 2, 0.05),
      p("human", "gate/caught", 200, 2, -0.01),
      p("human", "gate/progress_zombie", 100, 1, 0.3), // not logged at 200: its input was missing
      p("human", "gate/passed", 200, 2, 0),
      p("human", "gate/streak", 200, 2, 0),
    ]);
    expect(gateSummary(m)).toEqual({
      step: 200,
      passed: false,
      streak: 0,
      conditions: [
        { name: "balance", margin: 0.05, pass: true },
        { name: "caught", margin: -0.01, pass: false },
        { name: "progress_zombie", margin: null, pass: false },
      ],
    });
  });

  it("reports a passed gate", () => {
    const m = buildMetrics("run", [p("human", "gate/balance", 9, 1, 0), p("human", "gate/passed", 9, 1, 1), p("human", "gate/streak", 9, 1, 2)]);
    expect(gateSummary(m)).toMatchObject({ passed: true, streak: 2, conditions: [{ name: "balance", pass: true }] });
  });
});

import { describe, expect, it } from "vitest";

import { formatRoute, parseRoute, runHref, type Route } from "./router";

describe("parseRoute", () => {
  it("falls back to the run index", () => {
    expect(parseRoute("")).toEqual({ name: "runs", query: {} });
    expect(parseRoute("#/nope/x?q=1")).toEqual({ name: "runs", query: {} });
  });

  it("reads the run index filter", () => {
    expect(parseRoute("#/runs?q=league")).toEqual({ name: "runs", query: { q: "league" } });
  });

  it("defaults a run to its curves", () => {
    expect(parseRoute("#/runs/league-m6-stage1")).toEqual({
      name: "run",
      runId: "league-m6-stage1",
      tab: "curves",
      replayId: null,
      query: {},
    });
    expect(parseRoute("#/runs/a/bogus")).toMatchObject({ tab: "curves" });
  });

  it("reads curves query params and drops empty ones", () => {
    const r = parseRoute("#/runs/run%201/curves?q=gate&x=time&smooth=0.6&cmp=other&open=elo&empty=");
    expect(r).toEqual({
      name: "run",
      runId: "run 1",
      tab: "curves",
      replayId: null,
      query: { q: "gate", x: "time", smooth: "0.6", cmp: "other", open: "elo" },
    });
  });

  it("reads an episode with its tick", () => {
    expect(parseRoute("#/runs/r/episodes/r-it002450-e1?t=120")).toEqual({
      name: "run",
      runId: "r",
      tab: "episodes",
      replayId: "r-it002450-e1",
      query: { t: "120" },
    });
    // Only the episodes tab has a replay segment.
    expect(parseRoute("#/runs/r/league/x")).toMatchObject({ tab: "league", replayId: null });
  });

  it("reads replays and live", () => {
    expect(parseRoute("#/replays?outcome=caught")).toEqual({ name: "replays", replayId: null, query: { outcome: "caught" } });
    expect(parseRoute("#/replays/abc?t=5")).toEqual({ name: "replays", replayId: "abc", query: { t: "5" } });
    expect(parseRoute("#/live")).toEqual({ name: "live", matchId: null, query: {} });
    expect(parseRoute("#/live/m1")).toEqual({ name: "live", matchId: "m1", query: {} });
  });
});

describe("formatRoute", () => {
  const routes: Route[] = [
    { name: "runs", query: {} },
    { name: "runs", query: { q: "s1" } },
    { name: "run", runId: "league/odd id", tab: "curves", replayId: null, query: { open: "tactics/human/length_s", x: "time" } },
    { name: "run", runId: "r", tab: "league", replayId: null, query: {} },
    { name: "run", runId: "r", tab: "episodes", replayId: "r-door-h0014-z0013-z8-100", query: { t: "40" } },
    { name: "replays", replayId: null, query: { q: "x" } },
    { name: "replays", replayId: "abc", query: {} },
    { name: "live", matchId: null, query: {} },
    { name: "live", matchId: "m-1", query: {} },
  ];

  it("round-trips through parseRoute", () => {
    for (const r of routes) expect(parseRoute(formatRoute(r))).toEqual(r);
  });

  it("writes canonical hashes", () => {
    expect(formatRoute({ name: "runs", query: {} })).toBe("#/runs");
    expect(runHref("r1")).toBe("#/runs/r1/curves");
    expect(runHref("r1", "episodes", "e 1", { t: "3" })).toBe("#/runs/r1/episodes/e%201?t=3");
    // A replay id is dropped outside the episodes tab; empty query values are dropped.
    expect(formatRoute({ name: "run", runId: "r", tab: "league", replayId: "x", query: { q: "" } })).toBe("#/runs/r/league");
  });
});

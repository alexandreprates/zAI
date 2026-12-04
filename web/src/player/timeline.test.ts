import { describe, expect, it } from "vitest";

import {
  addEventMarkers,
  addTick,
  carrySpeed,
  clampTick,
  fmtMmSs,
  inDanger,
  nearestMarker,
  parseTick,
  seekBySeconds,
  stepSpeed,
  throttle,
  tickAtFraction,
  tickFraction,
  type Marker,
  type TickRange,
} from "./timeline";

describe("time and ticks", () => {
  it("formats mm:ss", () => {
    expect(fmtMmSs(0)).toBe("00:00");
    expect(fmtMmSs(102.9)).toBe("01:42");
    expect(fmtMmSs(300)).toBe("05:00");
    expect(fmtMmSs(3725)).toBe("62:05");
    expect(fmtMmSs(-3)).toBe("00:00");
    expect(fmtMmSs(NaN)).toBe("00:00");
  });

  it("clamps ticks to the replay", () => {
    expect(clampTick(-4, 600)).toBe(0);
    expect(clampTick(700, 600)).toBe(600);
    expect(clampTick(12.6, 600)).toBe(13);
    expect(clampTick(5, 0)).toBe(0);
  });

  it("seeks by seconds in whole decisions", () => {
    expect(seekBySeconds(100, 5, 0.5, 600)).toBe(110);
    expect(seekBySeconds(100, -5, 0.5, 600)).toBe(90);
    expect(seekBySeconds(4, -5, 0.5, 600)).toBe(0);
    expect(seekBySeconds(598, 5, 0.5, 600)).toBe(600);
    expect(seekBySeconds(10, 5, 0, 600)).toBe(10);
  });

  it("converts between ticks and scrubber positions", () => {
    expect(tickFraction(150, 600)).toBe(0.25);
    expect(tickFraction(900, 600)).toBe(1);
    expect(tickFraction(3, 0)).toBe(0);
    expect(tickAtFraction(0.25, 600)).toBe(150);
    expect(tickAtFraction(-0.2, 600)).toBe(0);
    expect(tickAtFraction(1.4, 600)).toBe(600);
  });

  it("steps through the speeds", () => {
    expect(stepSpeed(1, 1)).toBe(2);
    expect(stepSpeed(1, -1)).toBe(0.5);
    expect(stepSpeed(0.5, -1)).toBe(0.5);
    expect(stepSpeed(16, 1)).toBe(16);
    expect(stepSpeed(3, 1)).toBe(4); // 3 snaps to 2 (first nearest), then one faster
    expect(stepSpeed(0, 1)).toBe(1); // "max" of a live match snaps to the slowest
  });

  it("parses the ?t= deep link", () => {
    expect(parseTick("120")).toBe(120);
    expect(parseTick("0")).toBe(0);
    expect(parseTick(undefined)).toBeNull();
    expect(parseTick("-3")).toBeNull();
    expect(parseTick("1.5")).toBeNull();
    expect(parseTick("abc")).toBeNull();
  });

  it("derives the carrying speed", () => {
    expect(carrySpeed(0)).toBe(1);
    expect(carrySpeed(2)).toBeCloseTo(0.6);
    expect(carrySpeed(7)).toBe(0);
  });
});

describe("scrubber markers", () => {
  it("accumulates door and pickup events, ignoring walking and the spawn noise", () => {
    const markers: Marker[] = [];
    expect(addEventMarkers(markers, 0, [[1, 5, 5, 100]])).toBe(false);
    expect(addEventMarkers(markers, 10, [[0, 1, 1, 10]])).toBe(false);
    expect(addEventMarkers(markers, 40, [[2, 1, 1, 200]])).toBe(true);
    expect(addEventMarkers(markers, 12, [[0, 1, 1, 10], [1, 1, 1, 100]])).toBe(true);
    expect(markers).toEqual([
      { tick: 12, kind: "food" },
      { tick: 40, kind: "door" },
    ]);
  });

  it("adds nothing when a frame is seen again", () => {
    const markers: Marker[] = [];
    addEventMarkers(markers, 40, [[2, 1, 1, 200]]);
    expect(addEventMarkers(markers, 40, [[2, 1, 1, 200]])).toBe(false);
    expect(addEventMarkers(markers, 40, [[1, 1, 1, 100]])).toBe(true);
    expect(markers).toHaveLength(2);
  });

  it("finds the nearest marker within a tolerance", () => {
    const markers: Marker[] = [
      { tick: 12, kind: "food" },
      { tick: 40, kind: "door" },
    ];
    expect(nearestMarker(markers, 38, 5)?.kind).toBe("door");
    expect(nearestMarker(markers, 25, 5)).toBeNull();
    expect(nearestMarker(markers, 14, 30)?.kind).toBe("food");
  });

  it("merges danger ticks into ranges", () => {
    const ranges: TickRange[] = [];
    for (const t of [5, 6, 7, 20, 21]) addTick(ranges, t);
    expect(ranges).toEqual([
      [5, 7],
      [20, 21],
    ]);
    expect(addTick(ranges, 6)).toBe(false);
    addTick(ranges, 4);
    addTick(ranges, 12);
    expect(ranges).toEqual([
      [4, 7],
      [12, 12],
      [20, 21],
    ]);
    for (const t of [8, 9, 10, 11]) addTick(ranges, t);
    expect(ranges).toEqual([
      [4, 12],
      [20, 21],
    ]);
    addTick(ranges, 1);
    expect(ranges[0]).toEqual([1, 1]);
  });

  it("flags danger inside the fear distance", () => {
    expect(inDanger({ x: 0, y: 0 }, [[30, 0, 1, 0]])).toBe(false);
    expect(inDanger({ x: 0, y: 0 }, [[30, 0, 1, 0], [3, 4, 1, 0]])).toBe(true);
    expect(inDanger({ x: 0, y: 0 }, [])).toBe(false);
  });
});

describe("throttle", () => {
  function harness() {
    let t = 0;
    let pending: { cb: () => void; at: number } | null = null;
    const calls: number[] = [];
    const th = throttle(
      (v: number) => calls.push(v),
      100,
      () => t,
      {
        set: (cb, ms) => {
          pending = { cb, at: t + ms };
          return 1;
        },
        clear: () => (pending = null),
      },
    );
    const advance = (to: number): void => {
      if (pending && pending.at <= to) {
        t = pending.at;
        const cb = pending.cb;
        pending = null;
        cb();
      }
      t = to;
    };
    return { th, calls, advance };
  }

  it("runs the first call at once and the latest of a burst after the interval", () => {
    const { th, calls, advance } = harness();
    th.call(1);
    th.call(2);
    th.call(3);
    expect(calls).toEqual([1]);
    advance(100);
    expect(calls).toEqual([1, 3]);
    advance(250);
    th.call(4);
    expect(calls).toEqual([1, 3, 4]);
  });

  it("flushes and cancels a pending call", () => {
    const { th, calls, advance } = harness();
    th.call(1);
    th.call(2);
    th.flush();
    expect(calls).toEqual([1, 2]);
    th.call(3);
    th.cancel();
    advance(500);
    expect(calls).toEqual([1, 2]);
  });
});

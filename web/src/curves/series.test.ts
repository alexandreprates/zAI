import { describe, expect, it } from "vitest";

import { alignColumns, ema, nearestIndex, sortedColumn, valueAtOrBefore } from "./series";

describe("ema", () => {
  it("returns the input at weight 0", () => {
    expect(ema([1, 5, 2], 0)).toEqual([1, 5, 2]);
  });

  it("is debiased: a constant series stays constant", () => {
    for (const v of ema([3, 3, 3, 3], 0.9)) expect(v).toBeCloseTo(3, 12);
  });

  it("starts at the first value and lags behind a step", () => {
    const out = ema([0, 0, 10, 10, 10], 0.5);
    expect(out[0]).toBe(0);
    expect(out[2]).toBeGreaterThan(0);
    expect(out[2]).toBeLessThan(10);
    expect(out[4]).toBeGreaterThan(out[3]);
    expect(out[4]).toBeLessThan(10);
  });

  it("smooths more with a larger weight", () => {
    const noisy = [0, 10, 0, 10, 0, 10, 0, 10];
    const spread = (a: number[]) => Math.max(...a.slice(2)) - Math.min(...a.slice(2));
    expect(spread(ema(noisy, 0.9))).toBeLessThan(spread(ema(noisy, 0.3)));
  });
});

describe("alignColumns", () => {
  it("unions x and leaves gaps as null", () => {
    const { x, ys } = alignColumns([
      { x: [1, 2, 4], y: [10, 20, 40] },
      { x: [2, 3], y: [200, 300] },
    ]);
    expect(x).toEqual([1, 2, 3, 4]);
    expect(ys).toEqual([
      [10, 20, null, 40],
      [null, 200, 300, null],
    ]);
  });

  it("keeps the last of repeated x values and handles empty columns", () => {
    const { x, ys } = alignColumns([
      { x: [1, 1, 2], y: [1, 2, 3] },
      { x: [], y: [] },
    ]);
    expect(x).toEqual([1, 2]);
    expect(ys).toEqual([
      [2, 3],
      [null, null],
    ]);
  });
});

describe("sortedColumn", () => {
  it("returns sorted input as is and sorts the rest", () => {
    const x = [1, 2, 3];
    expect(sortedColumn(x, [4, 5, 6]).x).toBe(x);
    expect(sortedColumn([3, 1, 2], [30, 10, 20])).toEqual({ x: [1, 2, 3], y: [10, 20, 30] });
  });
});

describe("cursor lookups", () => {
  it("valueAtOrBefore skips gaps backwards", () => {
    expect(valueAtOrBefore([1, null, null, 4], 2)).toBe(1);
    expect(valueAtOrBefore([1, null, null, 4], 3)).toBe(4);
    expect(valueAtOrBefore([null, null], 1)).toBeNull();
    expect(valueAtOrBefore([1, 2], 10)).toBe(2);
  });

  it("nearestIndex finds the closest x", () => {
    expect(nearestIndex([], 3)).toBe(-1);
    expect(nearestIndex([10, 20, 30], 5)).toBe(0);
    expect(nearestIndex([10, 20, 30], 24)).toBe(1);
    expect(nearestIndex([10, 20, 30], 26)).toBe(2);
    expect(nearestIndex([10, 20, 30], 99)).toBe(2);
  });
});

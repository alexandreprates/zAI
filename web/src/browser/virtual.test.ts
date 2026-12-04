import { describe, expect, it } from "vitest";

import { firstVisible, scrollToReveal, stickyHeader, windowRange } from "./virtual";

describe("virtual list window", () => {
  it("renders the visible rows plus overscan", () => {
    expect(windowRange(0, 280, 28, 250, 4)).toEqual({ start: 0, end: 15 });
    expect(windowRange(2800, 280, 28, 250, 4)).toEqual({ start: 96, end: 115 });
  });

  it("clamps at both ends and for empty lists", () => {
    expect(windowRange(28 * 245, 280, 28, 250, 4)).toEqual({ start: 241, end: 250 });
    expect(windowRange(99999, 280, 28, 250, 4)).toEqual({ start: 250, end: 250 });
    expect(windowRange(-50, 280, 28, 3, 4)).toEqual({ start: 0, end: 3 });
    expect(windowRange(0, 280, 28, 0)).toEqual({ start: 0, end: 0 });
    expect(windowRange(0, 0, 28, 10, 2)).toEqual({ start: 0, end: 3 });
  });

  it("finds the first visible row", () => {
    expect(firstVisible(0, 28, 10)).toBe(0);
    expect(firstVisible(57, 28, 10)).toBe(2);
    expect(firstVisible(5000, 28, 10)).toBe(9);
    expect(firstVisible(10, 28, 0)).toBe(0);
  });

  it("picks the sticky group header", () => {
    const headers = [0, 5, 12];
    expect(stickyHeader(headers, 0)).toBe(0);
    expect(stickyHeader(headers, 4)).toBe(0);
    expect(stickyHeader(headers, 5)).toBe(5);
    expect(stickyHeader(headers, 40)).toBe(12);
    expect(stickyHeader([3], 1)).toBe(-1);
    expect(stickyHeader([], 7)).toBe(-1);
  });

  it("scrolls only as far as needed to reveal a row", () => {
    expect(scrollToReveal(5, 0, 280, 28)).toBe(0);
    expect(scrollToReveal(20, 0, 280, 28)).toBe(308);
    expect(scrollToReveal(2, 280, 280, 28)).toBe(56);
    expect(scrollToReveal(10, 280, 280, 28, 28)).toBe(252);
    expect(scrollToReveal(0, 100, 280, 28, 28)).toBe(0);
  });
});

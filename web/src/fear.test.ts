import { describe, expect, it } from "vitest";

import { easeFear, fearLevel } from "./fear";

describe("fearLevel", () => {
  const human = { x: 10, y: 10 };

  it("is 0 without zombies or with all of them far away", () => {
    expect(fearLevel(human, [])).toBe(0);
    expect(fearLevel(human, [[40, 10, 1, 0]])).toBe(0);
  });

  it("follows the nearest zombie, linearly between the far and near distances", () => {
    expect(fearLevel(human, [[40, 10, 1, 0], [20, 10, 1, 0]])).toBeCloseTo(0.5, 6);
    expect(fearLevel(human, [[10, 13, 0, 1]])).toBe(1);
  });
});

describe("easeFear", () => {
  it("moves towards the target without overshooting", () => {
    expect(easeFear(0, 1, 100)).toBeCloseTo(0.4, 6);
    expect(easeFear(0.9, 1, 100)).toBe(1);
    expect(easeFear(1, 0, 100)).toBeCloseTo(0.6, 6);
  });
});

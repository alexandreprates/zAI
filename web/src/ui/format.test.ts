import { describe, expect, it } from "vitest";

import { fmtAxis, fmtBytes, fmtClock, fmtElapsed, fmtSigned, fmtSteps, fmtValue, isLive, relTime } from "./format";

describe("formatting", () => {
  it("formats steps", () => {
    expect(fmtSteps(273_200_000)).toBe("273.2 M");
    expect(fmtSteps(12_300)).toBe("12.3 k");
    expect(fmtSteps(512)).toBe("512");
  });

  it("formats axis ticks without float noise", () => {
    expect(fmtAxis(250_000_000)).toBe("250M");
    expect(fmtAxis(15_000)).toBe("15k");
    expect(fmtAxis(0.1 + 0.2)).toBe("0.3");
    expect(fmtAxis(1500)).toBe("1500");
    expect(fmtAxis(0)).toBe("0");
  });

  it("formats values", () => {
    expect(fmtValue(null)).toBe("–");
    expect(fmtValue(Number.NaN)).toBe("–");
    expect(fmtValue(0)).toBe("0");
    expect(fmtValue(2)).toBe("2");
    expect(fmtValue(-300)).toBe("-300");
    expect(fmtValue(2.5)).toBe("2.500");
    expect(fmtValue(89.8)).toBe("89.80");
    expect(fmtValue(0.28715)).toBe("0.2872");
    expect(fmtValue(1327.9)).toBe("1327.9");
    expect(fmtValue(2_500_000)).toBe("2.50M");
    expect(fmtValue(0.00001234)).toBe("1.23e-5");
    expect(fmtSigned(0.137)).toBe("+0.1370");
    expect(fmtSigned(-0.5)).toBe("-0.5000");
    expect(fmtSigned(null)).toBe("–");
  });

  it("formats durations", () => {
    expect(fmtClock(102)).toBe("1:42");
    expect(fmtClock(3723)).toBe("1:02:03");
    expect(fmtElapsed(45)).toBe("45s");
    expect(fmtElapsed(5400)).toBe("1.5h");
    expect(fmtElapsed(720)).toBe("12m");
    expect(fmtElapsed(3 * 86400)).toBe("3d");
  });

  it("formats recency", () => {
    expect(relTime(1000, 1030)).toBe("just now");
    expect(relTime(1000, 1000 + 5 * 60)).toBe("5 min ago");
    expect(relTime(1000, 1000 + 2 * 3600)).toBe("2 h ago");
    expect(relTime(1000, 1000 + 3 * 86400)).toBe("3 d ago");
    expect(isLive(1000, 1100)).toBe(true);
    expect(isLive(1000, 1200)).toBe(false);
  });

  it("formats bytes", () => {
    expect(fmtBytes(14_500_000)).toBe("14.5 MB");
    expect(fmtBytes(281_000)).toBe("281 kB");
  });
});

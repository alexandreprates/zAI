// Latest state of a league's stage gate, read from the `gate/*` metrics (pure). Each condition
// logs its margin: it holds when the margin is finite and >= 0 (`zai_rl/league/gates.py`). A
// condition whose input is missing logs nothing at that evaluation, so one that lags behind
// the latest evaluation counts as failing with no value.

import type { RunMetrics } from "../metrics";

export interface GateCondition {
  name: string;
  /** `null`: no value at the latest evaluation. */
  margin: number | null;
  pass: boolean;
}

export interface GateSummary {
  /** Step of the latest gate evaluation. */
  step: number;
  passed: boolean;
  streak: number;
  conditions: GateCondition[];
}

export function gateSummary(m: RunMetrics): GateSummary | null {
  const last = new Map<string, { step: number; value: number }>();
  for (const s of m.series.values()) {
    if (!s.key.startsWith("gate/") || s.steps.length === 0) continue;
    const i = s.steps.length - 1;
    const name = s.key.slice("gate/".length);
    const prev = last.get(name);
    if (!prev || s.steps[i] > prev.step) last.set(name, { step: s.steps[i], value: s.values[i] });
  }
  if (last.size === 0) return null;
  let step = 0;
  for (const v of last.values()) step = Math.max(step, v.step);
  const at = (name: string): number | null => {
    const v = last.get(name);
    return v && v.step === step ? v.value : null;
  };
  const conditions: GateCondition[] = [...last.keys()]
    .filter((name) => name !== "passed" && name !== "streak")
    .sort()
    .map((name) => {
      const margin = at(name);
      return { name, margin, pass: margin !== null && Number.isFinite(margin) && margin >= 0 };
    });
  return { step, passed: (at("passed") ?? 0) >= 1, streak: at("streak") ?? 0, conditions };
}

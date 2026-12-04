// Gate checklist chips, shared by the Curves summary strip and the League tab.

import type { GateSummary } from "../curves/gates";
import { badge, h } from "./dom";
import { fmtSigned, fmtSteps } from "./format";

/** One chip per gate condition (check or cross, name, and its margin with `values`). */
export function gateChips(gate: GateSummary, values: boolean): HTMLElement[] {
  return gate.conditions.map((c) => {
    const margin = c.margin === null ? "no value" : fmtSigned(c.margin);
    const title = `gate/${c.name}: margin ${margin} at the latest evaluation (holds when >= 0)`;
    return badge(c.pass ? "pass" : "fail", values ? `${c.name} ${margin}` : c.name, title);
  });
}

/** "Gate passed" / "Gate open" badge with the streak and the step of the evaluation. */
export function gateStatus(gate: GateSummary): HTMLElement {
  const failing = gate.conditions.filter((c) => !c.pass).length;
  const text = gate.passed ? "Gate passed" : failing === 0 ? "Gate: all conditions hold" : `Gate: ${failing} of ${gate.conditions.length} failing`;
  return h(
    "span",
    { class: "gate-status" },
    badge(gate.passed || failing === 0 ? "pass" : "fail", text),
    h("span", { class: "muted", text: `streak ${gate.streak} · evaluated at ${fmtSteps(gate.step)}` }),
  );
}

"""Curriculum gates of the league (docs/ARCHITECTURE.md sections 4.8.1 and 4.10.3).

A gate is a set of conditions checked after a stage's minimum budget; it passes when every
condition holds at `consecutive` evaluations in a row. Each condition reports a margin (>= 0
passes) so the curves show how far a run is from advancing; a condition whose input is missing
(no arena result or probe yet) fails with margin NaN. The anchor thresholds are relative to the
scripted baselines measured at the start of each stage, except where the stage sets absolute
minimums.

Against its stage starter (4.10.3) each side must not regress head-to-head and must either show
progress (points of score or Elo over the starter) or have converged; convergence only counts
with a small exploitability probe gap, so a probe is needed only for a side that converged
without progress (`needs_probe`).
"""

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GateSpec:
    survived_min: float = 0.0  # human anchor: latest human vs scripted zombies
    survived_over_baseline: float = 0.0  # ... at least baseline + this
    caught_min: float = 0.0  # zombie anchor: latest zombies vs scripted human
    caught_times_baseline: float = 0.0  # ... at least this times the baseline
    caught_over_baseline: float = 0.0  # ... at least baseline + this
    caught_ci_above_baseline: bool = False  # Wilson lower bound above the baseline's upper
    balance: tuple[float, float] = (0.2, 0.8)  # group A zombie score s_z
    forgetting_min: float = 0.55  # each side's score against this stage's old snapshots
    # Against the stage starter, head-to-head against the last opponent snapshots (score):
    progress: bool = True  # False turns the three conditions below off
    regression_max: float = 0.03  # the latest may be at most this far below the starter
    progress_points: float = 0.05  # progress: this much above the starter, or ...
    progress_elo: float = 50.0  # ... this much Elo above it with the intervals apart
    probe_gap_max: float = 0.2  # a side that converged without progress needs a probe below this
    consecutive: int = 2


@dataclass
class GateInputs:
    survived: float
    caught: float
    caught_lo: float
    baseline_survived: float
    baseline_caught: float
    baseline_caught_hi: float
    s_z: float
    forgetting: dict[str, float] = field(default_factory=dict)  # side -> score (NaN: none)
    elo: dict[str, tuple[float, float, float]] = field(default_factory=dict)  # side -> latest
    elo_starter: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # side -> latest minus starter, mean score against the last opponent snapshots
    head_to_head: dict[str, float] = field(default_factory=dict)
    # side -> its last snapshots score the same against those opponents (within noise)
    converged: dict[str, bool] = field(default_factory=dict)
    probe_gap: dict[str, float] = field(default_factory=dict)


def progress_margin(spec: GateSpec, x: GateInputs, side: str) -> float:
    """Margin of the progress condition: by points of score or by Elo, whichever is larger."""
    by_points = x.head_to_head.get(side, math.nan) - spec.progress_points
    by_elo = math.nan
    if side in x.elo and side in x.elo_starter:
        (e, lo_e, _), (s, _, hi_s) = x.elo[side], x.elo_starter[side]
        by_elo = min(e - s - spec.progress_elo, lo_e - hi_s)
    finite = [m for m in (by_points, by_elo) if math.isfinite(m)]
    return max(finite) if finite else math.nan


def needs_probe(spec: GateSpec, x: GateInputs) -> list[str]:
    """Sides whose only way through the gate is convergence plus a probe they do not have."""
    if not spec.progress:
        return []
    return [
        side
        for side in ("human", "zombie")
        if progress_margin(spec, x, side) < 0
        and x.converged.get(side, False)
        and not math.isfinite(x.probe_gap.get(side, math.nan))
    ]


def margins(spec: GateSpec, x: GateInputs) -> dict[str, float]:
    """Margin of every condition (> 0 passes, NaN: input missing)."""
    out: dict[str, float] = {}
    need_s = max(spec.survived_min, x.baseline_survived + spec.survived_over_baseline)
    out["survived"] = x.survived - need_s
    need_c = max(
        spec.caught_min,
        spec.caught_times_baseline * x.baseline_caught,
        x.baseline_caught + spec.caught_over_baseline,
    )
    out["caught"] = x.caught - need_c
    if spec.caught_ci_above_baseline:
        out["caught_ci"] = x.caught_lo - x.baseline_caught_hi
    lo, hi = spec.balance
    out["balance"] = min(x.s_z - lo, hi - x.s_z) if math.isfinite(x.s_z) else math.nan
    for side in ("human", "zombie"):
        f = x.forgetting.get(side, math.nan)
        # No old snapshots yet: nothing to forget.
        out[f"forgetting_{side}"] = f - spec.forgetting_min if math.isfinite(f) else 1.0
        if spec.progress:
            h2h = x.head_to_head.get(side, math.nan)
            out[f"regression_{side}"] = h2h + spec.regression_max
            margin = progress_margin(spec, x, side)
            if margin < 0 and x.converged.get(side, False):
                # Converged without progress: the probe decides (NaN while there is none).
                margin = spec.probe_gap_max - x.probe_gap.get(side, math.nan)
            out[f"progress_{side}"] = margin
    return out


def passes(m: dict[str, float]) -> bool:
    return all(math.isfinite(v) and v >= 0 for v in m.values())


class GateTracker:
    """Counts consecutive passing evaluations of one stage's gate."""

    def __init__(self, spec: GateSpec):
        self.spec = spec
        self.streak = 0
        self.last: dict[str, float] = {}

    def update(self, x: GateInputs) -> bool:
        self.last = margins(self.spec, x)
        self.streak = self.streak + 1 if passes(self.last) else 0
        return self.streak >= self.spec.consecutive

    def failing(self) -> list[str]:
        return [k for k, v in self.last.items() if not (math.isfinite(v) and v >= 0)]

    def scalars(self) -> dict[str, Any]:
        out = {f"gate/{k}": v for k, v in self.last.items()}
        out["gate/passed"] = float(self.streak >= self.spec.consecutive)
        out["gate/streak"] = float(self.streak)
        return out

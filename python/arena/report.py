"""Run report of a league: the data the architect analyzes after every run.

Reads the league directory (`pool.json`, `arena.json`) and the metrics database and writes
`report.json` (every number) and `report.md` (the same as tables) next to them. The report states
facts and the quantities the stage gates look at (docs/ARCHITECTURE.md 4.10.3); the verdict and
the reading are the architect's and are added to the copy under `docs/reports/`.

    python -m arena.report --run-id ID [--out report.md]
"""

import argparse
import json
import os
import sqlite3
import statistics
from pathlib import Path
from typing import Any

LAST_STEPS = 10_000_000  # "late in the run" window of the trainer metrics
OPPONENTS = 3  # head-to-head comparisons use the last snapshots of the other side
SERIES = (
    ("human", "league/s_z"),
    ("human", "league/frozen_human"),
    ("zombie", "league/frozen_zombie"),
    ("human", "episode/survived"),
    ("zombie", "episode/caught"),
    ("human", "train/entropy"),
    ("zombie", "train/entropy"),
    ("human", "train/approx_kl"),
    ("zombie", "train/approx_kl"),
    ("human", "perf/steps_per_s"),
    ("zombie", "perf/gpu_peak_gb"),
)
TACTICS = (
    "zombie/encircled_fraction",
    "zombie/catch_sectors",
    "zombie/quiet_dispersion_m",
    "zombie/time_to_catch_s",
    "human/risky_pickup_fraction",
    "human/mean_carried",
    "human/heavy_fraction",
    "human/door_closes_per_episode",
    "human/defensive_closes_per_episode",
    "human/inside_fraction",
)


def load_metrics(db: Path, run_id: str) -> dict[tuple[str, str], list[tuple[int, float]]]:
    """(model, key) -> [(step, value)] of a run, by step."""
    out: dict[tuple[str, str], list[tuple[int, float]]] = {}
    if not db.is_file():
        return out
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT model, key, step, value FROM metrics WHERE run_id = ? ORDER BY step", (run_id,)
    )
    for model, key, step, value in rows:
        out.setdefault((model, key), []).append((step, value))
    con.close()
    return out


def series_stats(points: list[tuple[int, float]], last_steps: int = LAST_STEPS) -> dict[str, Any]:
    """Whole-run and late-run summary of one metric."""
    if not points:
        return {}
    values = [v for _, v in points]
    end = points[-1][0]
    late = [v for s, v in points if s >= end - last_steps] or values
    edge = max(1, len(values) // 10)
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "first": statistics.fmean(values[:edge]),
        "last": statistics.fmean(values[-edge:]),
        "late_mean": statistics.fmean(late),
        "late_median": statistics.median(late),
        "late_min": min(late),
        "late_max": max(late),
    }


def timeline(points: list[tuple[int, float]], bins: int = 10) -> list[float | None]:
    """Mean per tenth of the run."""
    if not points:
        return []
    start, end = points[0][0], points[-1][0]
    width = max(1, (end - start) / bins)
    out: list[list[float]] = [[] for _ in range(bins)]
    for step, value in points:
        out[min(bins - 1, int((step - start) / width))].append(value)
    return [statistics.fmean(b) if b else None for b in out]


def snapshots(arena: dict[str, Any], side: str) -> list[str]:
    """League snapshots of a side, oldest first."""
    entries = [e for e in arena["entries"] if e["side"] == side and e["source"] == "league"]
    return [e["id"] for e in sorted(entries, key=lambda e: (e["steps"], e["id"]))]


def score(cell: dict[str, Any] | None, side: str) -> float | None:
    """A side's score in a cross-play cell (the human's is stored; the zombies' is 1 - it)."""
    if cell is None:
        return None
    return cell["score"] if side == "human" else 1.0 - cell["score"]


def head_to_head(
    cells: dict[tuple[str, str], dict[str, Any]],
    side: str,
    mine: str,
    starter: str,
    foes: list[str],
) -> dict[str, Any]:
    """Score of `mine` minus the score of `starter`, against the same opponents."""
    rows = []
    for foe in foes:
        mine_key = (mine, foe) if side == "human" else (foe, mine)
        starter_key = (starter, foe) if side == "human" else (foe, starter)
        a, b = score(cells.get(mine_key), side), score(cells.get(starter_key), side)
        if a is not None and b is not None:
            rows.append({"opponent": foe, "latest": a, "starter": b, "gain": a - b})
    gain = statistics.fmean(r["gain"] for r in rows) if rows else None
    return {"rows": rows, "mean_gain": gain}


def converged(
    cells: dict[tuple[str, str], dict[str, Any]], side: str, snaps: list[str], foes: list[str]
) -> bool:
    """Whether the snapshots `snaps` of a side score the same against `foes`: every mean score
    lies inside every other's 95% interval (normal approximation on the pooled episodes).
    False with fewer than three snapshots or a missing cell (4.10.3)."""
    if len(snaps) < 3 or not foes:
        return False
    stats = []
    for snap in snaps:
        rows = [cells.get((snap, foe) if side == "human" else (foe, snap)) for foe in foes]
        if any(row is None for row in rows):
            return False
        mean = statistics.fmean(score(row, side) for row in rows)
        episodes = sum(row["episodes"] for row in rows)
        stats.append((mean, 1.96 * (mean * (1 - mean) / episodes) ** 0.5))
    return all(abs(a - b) <= half for a, half in stats for b, _ in stats)


def build(run_id: str, league_dir: Path, db: Path) -> dict[str, Any]:
    pool = json.loads((league_dir / "pool.json").read_text())
    arena = json.loads((league_dir / "arena.json").read_text())
    metrics = load_metrics(db, run_id)
    cells = {(c["human"], c["zombie"]): c for c in arena["crossplay"]}
    elo = {e["id"]: e for e in arena["entries"]}
    stage = pool.get("stage") or {}
    report: dict[str, Any] = {
        "run_id": run_id,
        "stage": stage.get("name"),
        "env_config": stage.get("env_config"),
        "zombie_counts": stage.get("zombie_counts"),
        "steps": pool.get("steps"),
        "stopped": pool.get("stopped"),
        "arena_latest": arena.get("latest"),
        "sides": {},
    }
    for side, foe_side in (("human", "zombie"), ("zombie", "human")):
        snaps = snapshots(arena, side)
        starter = (stage.get("starters") or {}).get(side) or f"{side}-starter"
        latest = arena.get("latest", {}).get(side) or (snaps[-1] if snaps else None)
        foes = snapshots(arena, foe_side)[-OPPONENTS:]
        scripted_foe, own_scripted = f"{foe_side}-scripted", f"{side}-scripted"
        foe_starter = (stage.get("starters") or {}).get(foe_side) or f"{foe_side}-starter"

        def cell(me: str, foe: str, side: str = side) -> dict[str, Any] | None:
            return cells.get((me, foe) if side == "human" else (foe, me))

        anchor, base = cell(latest, scripted_foe), cell(own_scripted, scripted_foe)
        rate = "survived" if side == "human" else "caught"
        last3 = [elo[s] for s in snaps[-3:] if s in elo]
        report["sides"][side] = {
            "starter": starter,
            "latest": latest,
            "snapshots": snaps,
            "elo": {
                k: {x: elo[v][x] for x in ("elo", "elo_lo", "elo_hi")}
                for k, v in (("latest", latest), ("starter", starter))
                if v in elo
            },
            "elo_snapshots": [{"id": e["id"], "elo": e["elo"]} for e in last3],
            "elo_spread_last3": (
                max(e["elo"] for e in last3) - min(e["elo"] for e in last3) if last3 else None
            ),
            "head_to_head": head_to_head(cells, side, latest, starter, foes),
            "converged_last3": converged(cells, side, snaps[-3:], foes),
            "anchor": {
                "rate": rate,
                "latest": anchor and anchor[rate],
                "scripted_baseline": base and base[rate],
            },
            "vs_opponent_starter": {
                "latest": score(cell(latest, foe_starter), side),
                "starter": score(cell(starter, foe_starter), side),
            },
            "pool": [
                {k: e.get(k) for k in ("id", "games", "p_learner", "weight")}
                for e in pool.get("sides", {}).get(foe_side, [])
            ],
        }
    learners = [
        c
        for c in arena["crossplay"]
        if c["human"].startswith("h0") and c["zombie"].startswith("z0")
    ]
    report["starved_learner_pairs"] = (
        statistics.fmean(c["starved"] for c in learners) if learners else None
    )
    report["metrics"] = {
        f"{model}:{key}": series_stats(metrics.get((model, key), [])) for model, key in SERIES
    }
    report["timeline"] = {
        f"{model}:{key}": timeline(metrics.get((model, key), [])) for model, key in SERIES[:5]
    }
    report["gate"] = {
        key: points[-1][1]
        for (_, key), points in sorted(metrics.items())
        if key.startswith("gate/")
    }
    tactics = arena.get("tactics") or {}
    report["tactics"] = {
        k: {
            "baseline": tactics.get("baseline", {}).get(k),
            "reference": tactics.get("reference", {}).get(k),
            "latest": tactics.get("latest", {}).get(k),
        }
        for k in TACTICS
    }
    ids = [
        e["id"] for e in sorted(arena["entries"], key=lambda e: (e["side"], e["steps"], e["id"]))
    ]
    report["crossplay"] = {
        "humans": [i for i in ids if elo[i]["side"] == "human"],
        "zombies": [i for i in ids if elo[i]["side"] == "zombie"],
        "caught": {f"{h}|{z}": c["caught"] for (h, z), c in cells.items()},
        "starved": {f"{h}|{z}": c["starved"] for (h, z), c in cells.items()},
    }
    report["elo"] = [
        {k: elo[i][k] for k in ("id", "side", "steps", "elo", "elo_lo", "elo_hi")} for i in ids
    ]
    trajectory = league_dir / "trajectory.json"
    report["trajectory"] = json.loads(trajectory.read_text()) if trajectory.is_file() else None
    ablations = league_dir / "ablations.json"
    report["ablations"] = json.loads(ablations.read_text()) if ablations.is_file() else None
    return report


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def markdown(r: dict[str, Any]) -> str:
    m = r["metrics"]
    lines = [
        f"# {r['run_id']}: run report (generated by `arena.report`)",
        "",
        f"Stage `{r['stage']}` (`{r['env_config']}`, zombie counts {r['zombie_counts']}), "
        f"{fmt(r['steps'])} env steps, stopped: {r['stopped'] or 'no'}. Arena latest: "
        f"{r['arena_latest']}. Verdict and reading: see the architect's section.",
        "",
        "## Gate quantities (docs/ARCHITECTURE.md 4.10.3)",
        "",
        "| Quantity | Human | Zombies |",
        "|---|---|---|",
    ]
    h, z = r["sides"]["human"], r["sides"]["zombie"]

    def both(label: str, f) -> None:
        lines.append(f"| {label} | {f(h)} | {f(z)} |")

    both("Latest vs starter", lambda s: f"{s['latest']} vs {s['starter']}")
    both(
        f"Head-to-head gain vs the last {OPPONENTS} opponent snapshots (score)",
        lambda s: fmt(s["head_to_head"]["mean_gain"]),
    )
    both(
        "Elo latest [95%] vs starter [95%]",
        lambda s: " vs ".join(
            f"{e['elo']:.0f} [{e['elo_lo']:.0f}, {e['elo_hi']:.0f}]"
            for e in (s["elo"].get("latest"), s["elo"].get("starter"))
            if e
        ),
    )
    both("Elo spread of the last 3 snapshots", lambda s: fmt(s["elo_spread_last3"], 0))
    both(
        "Last 3 snapshots score the same against those opponents (converged)",
        lambda s: "yes" if s["converged_last3"] else "no",
    )
    both(
        "Anchor vs the scripted opponent (scripted baseline)",
        lambda s: (
            f"{s['anchor']['rate']} {fmt(s['anchor']['latest'])} "
            f"({fmt(s['anchor']['scripted_baseline'])})"
        ),
    )
    both(
        "Score vs the other side's stage starter, latest (starter)",
        lambda s: (
            f"{fmt(s['vs_opponent_starter']['latest'])} "
            f"({fmt(s['vs_opponent_starter']['starter'])})"
        ),
    )
    s_z = m.get("human:league/s_z", {})
    lines += [
        "",
        f"- Balance, group A `s_z` over the last {LAST_STEPS // 1_000_000} M steps: mean "
        f"{fmt(s_z.get('late_mean'))}, min {fmt(s_z.get('late_min'))}, max "
        f"{fmt(s_z.get('late_max'))}.",
        f"- Guard: human frozen {fmt(m.get('human:league/frozen_human', {}).get('mean'))} of the "
        f"iterations, zombies {fmt(m.get('zombie:league/frozen_zombie', {}).get('mean'))}.",
        f"- Starvation in learner-vs-learner pairs: {fmt(r['starved_learner_pairs'])}.",
    ]
    if r["gate"]:
        lines.append(
            "- Trainer gate margins (last check): "
            + ", ".join(f"`{k[5:]}` {fmt(v)}" for k, v in r["gate"].items())
            + "."
        )
    lines += ["", "## Training dynamics", "", "| Metric | First 10% | Last 10% | Late median |"]
    lines.append("|---|---|---|---|")
    for key, stats in m.items():
        if stats:
            lines.append(
                f"| `{key}` | {fmt(stats['first'], 4)} | {fmt(stats['last'], 4)} | "
                f"{fmt(stats['late_median'], 4)} |"
            )
    lines += ["", "Per tenth of the run:", ""]
    for key, values in r["timeline"].items():
        if values:
            lines.append(f"- `{key}`: " + ", ".join(fmt(v, 2) for v in values))
    cp = r["crossplay"]
    lines += [
        "",
        "## Cross-play (caught rate; rows zombies, columns humans)",
        "",
        "| Zombie | " + " | ".join(cp["humans"]) + " |",
        "|---|" + "---|" * len(cp["humans"]),
    ]
    for zid in cp["zombies"]:
        row = [fmt(cp["caught"].get(f"{hid}|{zid}")) for hid in cp["humans"]]
        lines.append(f"| {zid} | " + " | ".join(row) + " |")
    lines += ["", "## Elo", "", "| Entry | Side | Steps | Elo [95%] |", "|---|---|---|---|"]
    for e in r["elo"]:
        lines.append(
            f"| {e['id']} | {e['side']} | {e['steps']} | "
            f"{e['elo']:.0f} [{e['elo_lo']:.0f}, {e['elo_hi']:.0f}] |"
        )
    lines += [
        "",
        "## Tactics (arena)",
        "",
        "The reference is the scripted bot of the judged side against the same learned opponent "
        "(4.10.2 b): scripted zombies against the latest human for `zombie/*`, the scripted "
        "human against the latest zombies for `human/*`.",
        "",
        "| Metric | Scripted pair | Reference | Latest pair |",
        "|---|---|---|---|",
    ]
    for key, v in r["tactics"].items():
        lines.append(
            f"| `{key}` | {fmt(v['baseline'])} | {fmt(v.get('reference'))} | {fmt(v['latest'])} |"
        )
    lines += trajectory_lines(r.get("trajectory"))
    lines += ablation_lines(r.get("ablations"))
    lines += ["", "## Opponents the learners played (pool)", ""]
    for side in ("human", "zombie"):
        games = ", ".join(
            f"{e['id']} {e['games']} / {fmt(e['p_learner'], 2)}" for e in r["sides"][side]["pool"]
        )
        lines.append(f"- {side} learner (games / its score): {games}")
    return "\n".join(lines) + "\n"


def trajectory_lines(t: dict[str, Any] | None) -> list[str]:
    """Trajectory analysis (`arena.trajectory`): the learned pair next to its references."""
    if not t:
        return ["", "## Trajectory analysis", "", "Not run (`python -m arena.trajectory`)."]
    pairs = t["pairs"]
    learned = pairs["learned"]
    # Older files have only the scripted pair.
    columns = [
        (title, pairs[key])
        for title, key in (
            ("Scripted zombies vs learned human", "ref_zombie"),
            ("Learned zombies vs scripted human", "ref_human"),
            ("Scripted pair", "scripted"),
        )
        if key in pairs
    ]

    def cell(v: dict[str, Any]) -> str:
        if v["mean"] is None:
            return "-"
        return f"{v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"

    lines = [
        "",
        "## Trajectory analysis (docs/ARCHITECTURE.md 4.10.2 c)",
        "",
        f"{t['episodes_per_count']} episodes per zombie count {t['zombie_counts']}, the latest "
        "snapshots against each other and the reference pairs on the same seeds; mean [95%]. "
        "Geometry, not intent. The zombies' rows are read against the scripted zombies facing "
        "the same learned human, the human's rows against the scripted human facing the same "
        "learned zombies (4.10.2 b); the scripted pair changes both sides at once.",
        "",
        "| Metric | Learned | " + " | ".join(title for title, _ in columns) + " |",
        "|---|---|" + "---|" * len(columns),
    ]
    empty = {"mean": None}
    for key in learned:
        cells = " | ".join(cell(pair.get(key, empty)) for _, pair in columns)
        lines.append(f"| `{key}` | {cell(learned[key])} | {cells} |")
    flagged = t.get("flagged", [])
    lines += ["", f"Flagged learned episodes: {len(flagged)}."]
    for item in [f for f in flagged if f.get("replay")]:
        lines.append(
            f"- replay `{item['replay']}` ({item['zombies']} zombies): {', '.join(item['flags'])}"
        )
    if "door_episodes" in t:
        doors = t["door_episodes"]
        lines += ["", f"Learned episodes in which the human closed a door: {len(doors)}."]
        for item in [d for d in doors if d.get("replay")]:
            lines.append(
                f"- replay `{item['replay']}` ({item['zombies']} zombies): "
                f"{item['door_closes']} closes"
            )
    return lines


def ablation_lines(a: dict[str, Any] | None) -> list[str]:
    """Door-mask (H3) and mixed-team (Z4) ablations (`arena.ablations`)."""
    if not a:
        return ["", "## Ablations", "", "Not run (`python -m arena.ablations`)."]
    lines = [
        "",
        "## Ablations (docs/ARCHITECTURE.md 4.10.2: H3 doors, Z4 mixed team)",
        "",
        f"{a['human']} against {a['zombie']}, {a['episodes_per_count']} episodes per zombie "
        f"count {a['zombie_counts']} and arm, same seeds.",
        "",
        "| Arm | Survived | Caught | Starved |",
        "|---|---|---|---|",
    ]
    for name, v in a["arms"].items():
        lines.append(
            f"| {name} | {fmt(v['survived'])} | {fmt(v['caught'])} | {fmt(v['starved'])} |"
        )
    for key, label in (
        ("h3_doors", "H3, survival lost without the close-door action"),
        ("z4_team", "Z4, catches of the full team over the half-scripted team"),
    ):
        v = a[key]
        lines.append(
            f"- {label}: {v['value']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}], threshold "
            f"{v['threshold']:.2f}: {'pass' if v['pass'] else 'not met'}."
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--league-dir", type=Path)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--out", type=Path, help="also write the Markdown here")
    args = parser.parse_args()
    root = Path(os.environ.get("ZAI_CHECKPOINT_DIR", "checkpoints"))
    league_dir = args.league_dir or root / "league" / args.run_id
    db = args.db or Path(os.environ.get("ZAI_DATA_DIR", "data")) / "metrics.db"
    report = build(args.run_id, league_dir, db)
    text = markdown(report)
    (league_dir / "report.json").write_text(json.dumps(report, indent=1))
    (league_dir / "report.md").write_text(text)
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()

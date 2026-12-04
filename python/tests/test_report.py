import json
import sqlite3

from arena.report import build, converged, head_to_head, markdown, series_stats, timeline


def entry(eid, side, source, steps, elo):
    return {
        "id": eid,
        "side": side,
        "source": source,
        "steps": steps,
        "elo": elo,
        "elo_lo": elo - 20,
        "elo_hi": elo + 20,
    }


def cell(human, zombie, caught, starved=0.0):
    survived = 1.0 - caught - starved
    return {
        "human": human,
        "zombie": zombie,
        "caught": caught,
        "starved": starved,
        "survived": survived,
        "score": survived + 0.5 * starved,
        "episodes": 384,
    }


def make_league(tmp_path):
    arena = {
        "entries": [
            entry("human-scripted", "human", "scripted", 0, 1000),
            entry("human-starter", "human", "distilled", 10, 1100),
            entry("h0001", "human", "league", 10, 1300),
            entry("h0002", "human", "league", 20, 1350),
            entry("zombie-scripted", "zombie", "scripted", 0, 1000),
            entry("zombie-starter", "zombie", "distilled", 10, 1400),
            entry("z0001", "zombie", "league", 10, 1420),
            entry("z0002", "zombie", "league", 20, 1500),
        ],
        "crossplay": [
            cell("human-scripted", "zombie-scripted", 0.2, 0.3),
            cell("human-scripted", "z0002", 0.9),
            cell("h0002", "zombie-scripted", 0.1, 0.1),
            cell("h0001", "zombie-starter", 0.4),
            cell("h0001", "z0002", 0.6),
            cell("h0002", "zombie-starter", 0.3),
            cell("h0002", "z0002", 0.5, 0.1),
            cell("h0002", "z0001", 0.4),
            cell("human-starter", "z0001", 0.8),
            cell("human-starter", "z0002", 0.9),
            cell("human-starter", "zombie-starter", 0.85),
        ],
        "latest": {"human": "h0002", "zombie": "z0002"},
        "tactics": {
            "baseline": {"zombie/encircled_fraction": 0.1},
            "reference": {"zombie/encircled_fraction": 0.2},
            "latest": {"zombie/encircled_fraction": 0.3},
        },
    }
    pool = {
        "steps": 200,
        "stopped": None,
        "stage": {
            "name": "s0_small",
            "env_config": "configs/env/s0_small.yaml",
            "zombie_counts": [6, 9, 12],
            "starters": {"human": "human-starter", "zombie": "zombie-starter"},
        },
        "sides": {
            "human": [{"id": "h0001", "games": 10, "p_learner": 0.4, "weight": 1.0}],
            "zombie": [{"id": "z0001", "games": 12, "p_learner": 0.6, "weight": 1.0}],
        },
    }
    (tmp_path / "arena.json").write_text(json.dumps(arena))
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    db = sqlite3.connect(tmp_path / "metrics.db")
    db.execute(
        "create table metrics (run_id text, model text, key text, step integer,"
        " wall_time real, value real)"
    )
    rows = [("run", "human", "league/s_z", s, 0.0, 0.5 - s / 1000) for s in range(0, 200, 10)]
    rows += [
        ("other", "human", "league/s_z", 0, 0.0, 9.0),
        ("run", "human", "gate/balance", 190, 0.0, 0.1),
    ]
    db.executemany("insert into metrics values (?, ?, ?, ?, ?, ?)", rows)
    db.commit()
    db.close()
    return tmp_path


def test_series_summaries():
    points = [(s, float(s)) for s in range(0, 100, 10)]
    stats = series_stats(points, last_steps=20)
    assert stats["n"] == 10 and stats["first"] == 0.0 and stats["last"] == 90.0
    assert stats["late_min"] == 70.0 and stats["late_median"] == 80.0
    assert series_stats([]) == {} and timeline([]) == []
    assert timeline(points, bins=5) == [5.0, 25.0, 45.0, 65.0, 85.0]


def test_head_to_head_uses_each_sides_score():
    cells = {("h1", "z_new"): cell("h1", "z_new", 0.6), ("h1", "z_old"): cell("h1", "z_old", 0.4)}
    zombie = head_to_head(cells, "zombie", "z_new", "z_old", ["h1", "missing"])
    assert abs(zombie["mean_gain"] - 0.2) < 1e-9 and len(zombie["rows"]) == 1
    human = head_to_head(
        {("h_new", "z1"): cell("h_new", "z1", 0.2), ("h_old", "z1"): cell("h_old", "z1", 0.5)},
        "human",
        "h_new",
        "h_old",
        ["z1"],
    )
    assert abs(human["mean_gain"] - 0.3) < 1e-9


def test_converged_needs_three_snapshots_inside_each_others_intervals():
    def cells(scores):
        return {(f"h{i}", "z1"): cell(f"h{i}", "z1", 1.0 - s) for i, s in enumerate(scores)}

    snaps = ["h0", "h1", "h2"]
    assert converged(cells([0.50, 0.52, 0.51]), "human", snaps, ["z1"])
    assert not converged(cells([0.50, 0.52, 0.65]), "human", snaps, ["z1"])
    assert not converged(cells([0.50, 0.52]), "human", snaps, ["z1"]), "a cell is missing"
    assert not converged(cells([0.50, 0.51, 0.52]), "human", snaps[:2], ["z1"])


def test_report_of_a_small_league(tmp_path):
    league = make_league(tmp_path)
    r = build("run", league, league / "metrics.db")
    z, h = r["sides"]["zombie"], r["sides"]["human"]
    assert (z["latest"], z["starter"]) == ("z0002", "zombie-starter")
    # Against h0001 and h0002: (0.6 - 0.4) and (0.55 - 0.3), zombie score = caught + starved / 2.
    assert abs(z["head_to_head"]["mean_gain"] - 0.225) < 1e-9
    assert z["anchor"] == {"rate": "caught", "latest": 0.9, "scripted_baseline": 0.2}
    assert h["anchor"]["latest"] == 0.8 and h["anchor"]["scripted_baseline"] == 0.5
    assert z["elo"]["latest"]["elo"] == 1500 and z["elo_spread_last3"] == 80
    assert r["metrics"]["human:league/s_z"]["n"] == 20, "only this run's rows"
    assert r["gate"] == {"gate/balance": 0.1}
    assert r["tactics"]["zombie/encircled_fraction"] == {
        "baseline": 0.1,
        "reference": 0.2,
        "latest": 0.3,
    }
    text = markdown(r)
    assert "| `zombie/encircled_fraction` | 0.100 | 0.200 | 0.300 |" in text
    assert "| z0002 |" in text and "1500 [1480, 1520] vs 1400 [1380, 1420]" in text


def test_trajectory_section_reads_against_the_reference_pairs():
    from arena.report import trajectory_lines

    value = {"mean": 0.5, "lo": 0.4, "hi": 0.6, "n": 10}
    base = {"episodes_per_count": 4, "zombie_counts": [8], "flagged": []}
    old = trajectory_lines({**base, "pairs": {"learned": {"m": value}, "scripted": {"m": value}}})
    assert "| Metric | Learned | Scripted pair |" in old
    pairs = {"learned": {"m": value, "new": value}, "ref_zombie": {"m": value}, "scripted": {}}
    new = trajectory_lines({**base, "pairs": pairs})
    assert "| Metric | Learned | Scripted zombies vs learned human | Scripted pair |" in new
    assert "| `new` | 0.500 [0.400, 0.600] | - | - |" in new
    assert not any("closed a door" in line for line in new), "reports without the list"
    doors = [{"zombies": 8, "seed": 1, "door_closes": 2, "replay": "run-door-z8-3"}]
    listed = trajectory_lines({**base, "pairs": pairs, "door_episodes": doors})
    assert "Learned episodes in which the human closed a door: 1." in listed
    assert "- replay `run-door-z8-3` (8 zombies): 2 closes" in listed

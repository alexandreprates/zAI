import json
import sys
import threading

import numpy as np
import pytest
import torch
import yaml

from zai_env.config import config_dir, load_config
from zai_env.vec import OUTCOME_CAUGHT, OUTCOME_STARVED, OUTCOME_TRUNCATED
from zai_rl import train_league
from zai_rl.envs import MatchTrainingEnv, league_groups
from zai_rl.league.pool import Entry, Pool
from zai_rl.league.slots import OpponentSlots
from zai_rl.models import HumanActor, ZombieActor
from zai_rl.train_league import Guard, LeagueParams, main, save_snapshot


@pytest.fixture(scope="module")
def tiny_cfg():
    return load_config(
        config_dir() / "s0_small.yaml", overrides={"episode_cap_s": 10.0}, env_overrides=False
    )


def test_groups_split_kinds_and_counts():
    groups = league_groups(16, [2, 3], (0.5, 0.25, 0.25))
    assert [(g.kind, g.zombie_count, g.num_envs) for g in groups] == [
        ("B", 2, 2),
        ("B", 3, 2),
        ("A", 2, 4),
        ("A", 3, 4),
        ("C", 2, 2),
        ("C", 3, 2),
    ]


def test_match_env_rows_round_trip(tiny_cfg):
    env = MatchTrainingEnv(tiny_cfg, league_groups(16, [2, 3], (0.5, 0.25, 0.25)), num_threads=1)
    assert env.num_agents == 4 * 2 + 4 * 3 + 2 * 2 + 2 * 3 + 2 * 2 + 2 * 3
    assert set(env.kind[env.human_rows]) == {"A", "B"}
    assert set(env.kind[env.zombie_envs]) == {"A", "C"}
    # Every learner agent points at its own env in the learner's env axis.
    np.testing.assert_array_equal(
        env.zombie_envs[env.zombie_agent_env], env.agent_env[env.zombie_agents]
    )
    assert set(env.kind[env.agent_env[env.opp_zombie_agents]]) == {"B"}
    # Learner rows are contiguous, so they are selected by slicing.
    for sel, rows in (
        (env.human_sel, env.human_rows),
        (env.zombie_env_sel, env.zombie_envs),
        (env.zombie_agent_sel, env.zombie_agents),
    ):
        assert isinstance(sel, slice)
        np.testing.assert_array_equal(np.arange(env.num_agents)[sel], rows)
    obs = env.reset()
    step = env.step(np.zeros((16, 2), dtype=np.int64), np.full(env.num_agents, 16))
    hv, zv = env.human_view(step), env.zombie_view(step)
    np.testing.assert_array_equal(hv.next.obs, step.next.human_obs[env.human_rows])
    assert zv.next.obs.shape == (len(env.zombie_agents), obs.zombie_obs.shape[1])
    assert zv.terminated.shape == (len(env.zombie_envs),)


def test_pool_pfsp_weights_decay_eviction_and_round_trip(tmp_path):
    pool = Pool(cap=4, decay=0.5, pfsp="hard", uniform=0.0, protect_every=2)
    for i in range(4):
        pool.add(Entry(pool.next_id("zombie"), "zombie", f"z{i}.pt", source="league"))
    ids = [e.id for e in pool.entries["zombie"] if not e.scripted]
    assert len(pool.entries["zombie"]) == 4  # scripted + 3 left after evicting the oldest
    assert pool.get(ids[0]).protected or pool.get(ids[1]).protected  # every 2nd snapshot
    for _ in range(20):
        pool.record("human", ids[-1], 1.0)  # the human always beats the newest
    pool.end_iteration()
    w = pool.weights("human")
    assert w[ids[-1]] < min(v for k, v in w.items() if k != ids[-1])
    assert abs(sum(w.values()) - 1) < 1e-9
    # Decay: n = 0.5 * 20 + 0 after another iteration.
    pool.end_iteration()
    assert pool.scores["human"][ids[-1]].n == 10.0
    rng = np.random.default_rng(0)
    draws = [pool.sample("human", rng).id for _ in range(3000)]
    freq = {k: draws.count(k) / len(draws) for k in w}
    assert all(abs(freq[k] - w[k]) < 0.03 for k in w)
    back = Pool.from_state_dict(pool.state_dict())
    assert back.weights("human") == pool.weights("human")
    pool.write_summary(tmp_path / "pool.json")


def test_guard_engages_after_consecutive_windows_and_releases():
    g = Guard(LeagueParams(guard_windows=2))
    caught = np.full(10, OUTCOME_CAUGHT)
    g.update(caught)
    assert g.state == 0
    g.update(caught)
    assert g.state == 1
    assert g.overrides("human", 4) == (5, 1.0, False)
    assert g.overrides("zombie", 3) == (3, 0.5, False)
    g.update(np.array([OUTCOME_CAUGHT] * 5 + [OUTCOME_TRUNCATED] * 5))
    assert g.state == 0
    for _ in range(2):
        g.update(np.full(10, OUTCOME_STARVED))
    assert g.alarm


def test_freeze_guard_skips_the_winning_side_only_while_engaged():
    g = Guard(LeagueParams(guard_windows=2, guard_low=0.3, guard_mode="freeze"))
    assert g.overrides("human", 4) == (4, 1.0, False)
    for _ in range(2):
        g.update(np.full(10, OUTCOME_TRUNCATED))
    assert g.state == -1
    assert g.overrides("human", 4) == (4, 1.0, True)
    assert g.overrides("zombie", 4) == (5, 1.0, False)
    g.update(np.array([OUTCOME_CAUGHT] * 5 + [OUTCOME_TRUNCATED] * 5))
    assert g.state == 0 and not g.overrides("human", 4)[2]


def test_scripted_share_per_learner_side():
    p = LeagueParams(scripted_share={"human": 0.2, "zombie": 0.0})
    assert p.scripted_for("human") == 0.2 and p.scripted_for("zombie") == 0.0
    assert LeagueParams(scripted_share=0.3).scripted_for("zombie") == 0.3


def test_lr_floor_stops_the_linear_decay():
    from zai_rl.algos.common import scheduled_lr

    for progress, frac in ((0.0, 1.0), (0.4, 0.6), (0.9, 0.5), (1.0, 0.5)):
        assert scheduled_lr(3e-4, progress, 0.5) == pytest.approx(3e-4 * frac)
    assert scheduled_lr(3e-4, 1.0) == 0.0, "no floor by default"
    assert scheduled_lr(3e-4, 0.0, 0.5, 0.5) == pytest.approx(1.5e-4)


def test_slots_never_switch_an_opponent_within_an_episode(tiny_cfg, tmp_path):
    env = MatchTrainingEnv(tiny_cfg, league_groups(16, [2], (0.5, 0.25, 0.25)), num_threads=1)
    pool = Pool()
    for i in range(3):
        path = tmp_path / f"z{i}.pt"
        save_snapshot(path, ZombieActor(hidden=8), "zombie", i, "s0_small")
        pool.add(Entry(f"z{i}", "zombie", str(path)))
    slots = OpponentSlots(
        "zombie",
        env,
        pool,
        torch.device("cpu"),
        np.random.default_rng(1),
        slots=3,
        scripted_share=0.3,
        lease_iters=1,
    )
    obs = env.reset()
    entry_at_start = dict(slots.env_entry)
    seen = set()
    for it in range(1, 40):
        za = np.zeros(env.num_agents, dtype=np.int64)
        za[slots.rows] = slots.act(obs)
        step = env.step(np.zeros((16, 2), dtype=np.int64), za)
        done = step.terminated | step.truncated
        for e in slots.envs:
            if not done[e]:
                assert slots.env_entry[int(e)] == entry_at_start[int(e)]
        slots.episodes_ended(done, step.outcome, lambda o: 1.0)
        entry_at_start = dict(slots.env_entry)
        slots.end_iteration(it)
        seen.update(slots.resident())
        obs = step.next
    assert len(seen) >= 3, "leases rotate the resident entries"
    assert sum(s.games for s in pool.scores["human"].values()) > 0


def test_tiny_league_trains_snapshots_and_resumes(tiny_cfg, tmp_path, monkeypatch):
    env_path = tmp_path / "env.yaml"
    env_path.write_text(yaml.safe_dump(tiny_cfg))
    starters = {}
    for side in ("human", "zombie"):
        actor = HumanActor(hidden=16) if side == "human" else ZombieActor(hidden=16)
        path = tmp_path / f"{side}_seed.pt"
        save_snapshot(path, actor, side, 0, "s0_small")
        starters[side] = path
    cfg = {
        "env_config": str(env_path),
        "zombie_counts": [2],
        "num_envs": 8,
        "total_steps": 3 * 16 * 8,
        "num_threads": 1,
        "device": "cpu",
        "eval_every": 3,
        "eval_episodes": 2,
        "checkpoint_every": 2,
        "replay_every": 2,
        "replay_episodes": 1,
        "seeds": [
            {"side": "human", "path": str(starters["human"])},
            {"side": "zombie", "path": str(starters["zombie"])},
        ],
        "league": {"snapshot_every_steps": 2 * 16 * 8, "guard_window": 1, "lease_iters": 1},
        "human": {"rollout": 16, "bptt": 8, "minibatches": 2, "epochs": 1, "hidden": 16},
        "zombie": {"rollout": 16, "bptt": 8, "minibatches": 2, "epochs": 1, "hidden": 16},
    }
    cfg_path = tmp_path / "league.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("ZAI_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("ZAI_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("ZAI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("ZAI_SERVER_URL", raising=False)
    monkeypatch.setattr(sys, "argv", ["league", "--config", str(cfg_path), "--run-id", "lg"])
    main()
    league_pt = tmp_path / "ckpt" / "league" / "lg" / "league.pt"
    state = torch.load(league_pt, weights_only=False)
    assert state["iteration"] == 3
    snaps = [e for e in state["pool"]["entries"]["zombie"] if e["source"] == "league"]
    assert len(snaps) == 3, "at the start, after two iterations and at the end of the budget"
    assert (tmp_path / "data" / "leagues" / "lg" / "pool.json").is_file()
    assert (tmp_path / "data" / "models" / "lg-human.onnx").is_file()
    replays = sorted(p.name for p in (tmp_path / "data" / "replays").iterdir())
    assert len(replays) == 2 and all(name.startswith("lg-it") for name in replays), replays
    # Resume for one more iteration: the pool state carries over.
    cfg["total_steps"] = 4 * 16 * 8
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(
        sys,
        "argv",
        ["league", "--config", str(cfg_path), "--run-id", "lg", "--resume", str(league_pt)],
    )
    main()
    state2 = torch.load(league_pt, weights_only=False)
    assert state2["iteration"] == 4
    assert state2["pool"]["snapshots"]["zombie"] >= state["pool"]["snapshots"]["zombie"]


def test_a_gate_that_needs_probes_exits_and_passes_after_them(tiny_cfg, tmp_path, monkeypatch):
    env_path = tmp_path / "env.yaml"
    env_path.write_text(yaml.safe_dump(tiny_cfg))
    cfg = {
        "num_envs": 8,
        "zombie_counts": [2],
        "total_steps": 20 * 16 * 8,
        "num_threads": 1,
        "device": "cpu",
        "eval_every": 0,
        "gate_every": 2,
        "gate_settle_caps": 0,
        "gate_episodes": 2,
        "checkpoint_every": 100,
        "probe_exit": True,
        "stages": [
            {
                "name": "a",
                "env_config": str(env_path),
                "zombie_counts": [2],
                "min_steps": 0,
                "max_steps": 20 * 16 * 8,
                "gate": {"balance": [0.0, 1.0], "forgetting_min": 0.0, "consecutive": 1},
            }
        ],
        "league": {"guard_window": 1, "snapshot_every_steps": 10**9},
        "human": {"rollout": 16, "bptt": 8, "minibatches": 2, "epochs": 1, "hidden": 16},
        "zombie": {"rollout": 16, "bptt": 8, "minibatches": 2, "epochs": 1, "hidden": 16},
    }
    cfg_path = tmp_path / "league.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("ZAI_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("ZAI_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("ZAI_DATA_DIR", raising=False)
    monkeypatch.delenv("ZAI_SERVER_URL", raising=False)
    # The arena says: the human progressed, the zombies converged without progress.
    monkeypatch.setattr(
        train_league.League,
        "read_arena",
        lambda self: {
            "elo": {},
            "elo_starter": {},
            "head_to_head": {"human": 0.1, "zombie": 0.0},
            "converged": {"human": False, "zombie": True},
        },
    )
    monkeypatch.setattr(sys, "argv", ["league", "--config", str(cfg_path), "--run-id", "pr"])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == train_league.PROBE_EXIT
    league_dir = tmp_path / "ckpt" / "league" / "pr"
    state = torch.load(league_dir / "league.pt", weights_only=False)
    assert state["iteration"] == 2 and state["stopped"] is None
    # The probes ran: a small gap lets the converged side through.
    row = {"side": "zombie", "league_steps": state["steps"], "gap": 0.05}
    (league_dir / "probes.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["league", "--config", str(cfg_path), "--run-id", "pr"]
        + ["--resume", str(league_dir / "league.pt")],
    )
    main()
    state = torch.load(league_dir / "league.pt", weights_only=False)
    assert state["stopped"] == "passed" and state["iteration"] == 4


def test_an_interrupt_saves_the_state_and_exits_for_a_resume(tiny_cfg, tmp_path, monkeypatch):
    env_path = tmp_path / "env.yaml"
    env_path.write_text(yaml.safe_dump(tiny_cfg))
    cfg = {
        "env_config": str(env_path),
        "zombie_counts": [2],
        "num_envs": 8,
        "total_steps": 5 * 16 * 8,
        "num_threads": 1,
        "device": "cpu",
        "eval_every": 0,
        "checkpoint_every": 100,  # only the interrupt saves
        "league": {"snapshot_every_steps": 10**9, "guard_window": 1},
        "human": {"rollout": 16, "bptt": 8, "minibatches": 2, "epochs": 1, "hidden": 16},
        "zombie": {"rollout": 16, "bptt": 8, "minibatches": 2, "epochs": 1, "hidden": 16},
    }
    cfg_path = tmp_path / "league.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("ZAI_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("ZAI_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("ZAI_DATA_DIR", raising=False)
    monkeypatch.delenv("ZAI_SERVER_URL", raising=False)
    # As if SIGTERM arrived during the first iteration.
    new_event = threading.Event
    requested = new_event()
    requested.set()
    monkeypatch.setattr(threading, "Event", lambda: requested)
    monkeypatch.setattr(sys, "argv", ["league", "--config", str(cfg_path), "--run-id", "it"])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == train_league.INTERRUPTED_EXIT
    league_pt = tmp_path / "ckpt" / "league" / "it" / "league.pt"
    state = torch.load(league_pt, weights_only=False)
    assert state["iteration"] == 1 and state["stopped"] is None
    # The resumed league runs to its budget.
    monkeypatch.setattr(threading, "Event", new_event)
    monkeypatch.setattr(
        sys,
        "argv",
        ["league", "--config", str(cfg_path), "--run-id", "it", "--resume", str(league_pt)],
    )
    main()
    assert torch.load(league_pt, weights_only=False)["iteration"] == 5


@pytest.mark.parametrize(
    "name",
    [
        "league_cpu.yaml",
        "league_s0small_gpu.yaml",
        "league_s0small_short3_gpu.yaml",
        "league_m6_gpu.yaml",
        "league_s1_10min_gpu.yaml",
    ],
)
def test_league_configs_load(name):
    from zai_env.config import config_dir as env_dir
    from zai_rl.train_league import LeagueConfig

    cfg = LeagueConfig.load(env_dir().parent / "train" / name, {})
    assert cfg.human.num_envs == len(
        [
            g
            for g in league_groups(cfg.num_envs, cfg.zombie_counts, cfg.league.shares)
            for _ in range(g.num_envs)
            if g.kind in "AB"
        ]
    )


def test_gate_margins_follow_the_baselines_and_skip_disabled_conditions():
    import math

    from zai_rl.league.gates import GateInputs, GateSpec, GateTracker, margins

    spec = GateSpec(
        survived_min=0.6,
        survived_over_baseline=0.1,
        caught_times_baseline=3,
        caught_over_baseline=0.15,
        caught_ci_above_baseline=True,
        progress=False,
        consecutive=2,
    )
    x = GateInputs(
        survived=0.75,
        caught=0.20,
        caught_lo=0.17,
        baseline_survived=0.62,
        baseline_caught=0.043,
        baseline_caught_hi=0.06,
        s_z=0.5,
        forgetting={"human": 0.6, "zombie": math.nan},
    )
    m = margins(spec, x)
    assert abs(m["survived"] - (0.75 - 0.72)) < 1e-9
    assert abs(m["caught"] - (0.20 - 0.193)) < 1e-9
    assert "progress_human" not in m and "regression_zombie" not in m
    t = GateTracker(spec)
    assert not t.update(x)  # first passing evaluation
    assert t.update(x) and t.scalars()["gate/passed"] == 1.0


def test_gate_against_the_stage_starter_progress_or_convergence_with_a_probe():
    import math

    from zai_rl.league.gates import GateInputs, GateSpec, margins, needs_probe, passes

    spec = GateSpec()

    def inputs(**kw):
        base = dict(
            survived=1.0,
            caught=1.0,
            caught_lo=1.0,
            baseline_survived=0.0,
            baseline_caught=0.0,
            baseline_caught_hi=0.0,
            s_z=0.5,
        )
        return GateInputs(**{**base, **kw})

    # Progress by points on one side, by Elo with the intervals apart on the other.
    x = inputs(
        head_to_head={"human": 0.08, "zombie": 0.01},
        elo={"zombie": (1460.0, 1440.0, 1480.0)},
        elo_starter={"zombie": (1400.0, 1380.0, 1420.0)},
    )
    m = margins(spec, x)
    assert abs(m["progress_human"] - 0.03) < 1e-9 and abs(m["progress_zombie"] - 10.0) < 1e-9
    assert passes(m) and needs_probe(spec, x) == []
    # Overlapping Elo intervals are not progress.
    x.elo_starter["zombie"] = (1400.0, 1380.0, 1450.0)
    assert margins(spec, x)["progress_zombie"] < 0 and not passes(margins(spec, x))
    # More than 3 points below the starter is a regression, whatever else holds.
    x = inputs(head_to_head={"human": 0.08, "zombie": -0.05})
    assert margins(spec, x)["regression_zombie"] < 0
    # Converged without progress: the probe decides, and is asked for while missing.
    x = inputs(head_to_head={"human": 0.08, "zombie": 0.0}, converged={"zombie": True})
    assert needs_probe(spec, x) == ["zombie"] and math.isnan(margins(spec, x)["progress_zombie"])
    x.probe_gap["zombie"] = 0.05
    assert needs_probe(spec, x) == [] and passes(margins(spec, x))
    x.probe_gap["zombie"] = 0.3
    assert not passes(margins(spec, x)), "an exploitable plateau does not pass"
    # No arena result yet: nothing passes and no probe is asked for.
    x = inputs()
    assert not passes(margins(spec, x)) and needs_probe(spec, x) == []


def test_league_advances_through_stages_when_the_gate_passes(tiny_cfg, tmp_path, monkeypatch):
    s0 = dict(tiny_cfg)
    path_a = tmp_path / "a.yaml"
    path_a.write_text(yaml.safe_dump(tiny_cfg))
    path_b = tmp_path / "b.yaml"
    path_b.write_text(yaml.safe_dump({**s0, "map_size_m": 100.0}))
    open_gate = {
        "balance": [0.0, 1.0],
        "forgetting_min": 0.0,
        "progress": False,
        "consecutive": 1,
    }
    cfg = {
        "num_envs": 8,
        "zombie_counts": [2],
        "total_steps": 100 * 16 * 8,
        "num_threads": 1,
        "device": "cpu",
        "eval_every": 0,
        "gate_every": 2,
        "gate_settle_caps": 0,
        "gate_episodes": 2,
        "checkpoint_every": 100,
        "stages": [
            {
                "name": "a",
                "env_config": str(path_a),
                "zombie_counts": [2],
                "min_steps": 0,
                "max_steps": 10 * 16 * 8,
                "gate": open_gate,
            },
            {
                "name": "b",
                "env_config": str(path_b),
                "zombie_counts": [2, 3],
                "max_steps": 2 * 16 * 8,
                "num_envs": 6,  # fewer matches than the league's 8
            },
        ],
        "league": {"guard_window": 1, "snapshot_every_steps": 10**9},
        "human": {"rollout": 16, "bptt": 8, "minibatches": 2, "epochs": 1, "hidden": 16},
        "zombie": {"rollout": 16, "bptt": 8, "minibatches": 2, "epochs": 1, "hidden": 16},
    }
    cfg_path = tmp_path / "league.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("ZAI_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("ZAI_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("ZAI_DATA_DIR", raising=False)
    monkeypatch.delenv("ZAI_SERVER_URL", raising=False)
    monkeypatch.setattr(sys, "argv", ["league", "--config", str(cfg_path), "--run-id", "st"])
    main()
    state = torch.load(tmp_path / "ckpt" / "league" / "st" / "league.pt", weights_only=False)
    assert state["stage_index"] == 1
    assert [h["result"] for h in state["history"]] == ["passed", "completed"]
    assert state["history"][0]["end"] == 2 * 16 * 8, "the gate passed at its first check"
    # Stage b runs 6 matches: 3 iterations of 16 * 6 steps to pass its 2 * 16 * 8 budget.
    assert state["steps"] == 2 * 16 * 8 + 3 * 16 * 6
    assert state["iteration"] == 2 + 3
    finals = [e["id"] for e in state["pool"]["entries"]["human"] if e["source"] == "stage_final"]
    assert finals == ["human-a-final"], "the pool restarts from the previous stage's finals"
    assert state["starters"]["zombie"] == "zombie-a-final"
    pool = json.loads((tmp_path / "ckpt" / "league" / "st" / "pool.json").read_text())
    assert pool["stage"]["name"] == "b" and pool["stage"]["zombie_counts"] == [2, 3]
    # With --hold-stage the gate still passes but the league stays on stage a.
    monkeypatch.setattr(
        sys,
        "argv",
        ["league", "--config", str(cfg_path), "--run-id", "hold", "--hold-stage"]
        + ["--total-steps", str(6 * 16 * 8)],
    )
    main()
    held = torch.load(tmp_path / "ckpt" / "league" / "hold" / "league.pt", weights_only=False)
    assert held["stage_index"] == 0 and held["steps"] == 6 * 16 * 8
    # Resumed without --hold-stage, the held league advances at once, with no new gate check.
    league_pt = tmp_path / "ckpt" / "league" / "hold" / "league.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        ["league", "--config", str(cfg_path), "--run-id", "hold", "--resume", str(league_pt)]
        + ["--total-steps", str(7 * 16 * 8)],
    )
    main()
    moved = torch.load(league_pt, weights_only=False)
    assert moved["stage_index"] == 1
    assert moved["history"][0] == {"stage": "a", "start": 0, "end": 6 * 16 * 8, "result": "passed"}


def test_gate_checks_wait_for_the_matches_to_desynchronize(tiny_cfg, tmp_path, monkeypatch):
    """Right after a start every match is young, so `s_z` over-counts catches: no gate check."""
    path = tmp_path / "a.yaml"
    path.write_text(yaml.safe_dump(tiny_cfg))
    checks = []
    monkeypatch.setattr(
        train_league.League, "check_gate", lambda self: checks.append(self.iteration) or {}
    )
    cfg = {
        "num_envs": 8,
        "zombie_counts": [2],
        "total_steps": 6 * 16 * 8,
        "num_threads": 1,
        "device": "cpu",
        "eval_every": 0,
        "gate_every": 1,
        "checkpoint_every": 100,
        "stages": [
            {
                "name": "a",
                "env_config": str(path),
                "zombie_counts": [2],
                "min_steps": 0,
                "max_steps": 10**9,
                "gate": {"consecutive": 99},
            }
        ],
        "league": {"guard_window": 1, "snapshot_every_steps": 10**9},
        "human": {"rollout": 16, "bptt": 8, "minibatches": 2, "epochs": 1, "hidden": 16},
        "zombie": {"rollout": 16, "bptt": 8, "minibatches": 2, "epochs": 1, "hidden": 16},
    }
    cfg_path = tmp_path / "league.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("ZAI_CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("ZAI_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("ZAI_DATA_DIR", raising=False)
    monkeypatch.delenv("ZAI_SERVER_URL", raising=False)
    monkeypatch.setattr(sys, "argv", ["league", "--config", str(cfg_path), "--run-id", "settle"])
    main()
    # 10 s caps and 8 s per iteration: two caps are over from iteration 3.
    assert checks == [3, 4, 5, 6]

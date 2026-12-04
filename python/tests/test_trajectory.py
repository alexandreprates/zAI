import numpy as np

from arena.trajectory import (
    FLAGS,
    Trajectories,
    analyze,
    cutoff_fraction,
    door_episodes,
    flagged,
    ring,
    sectors_occupied,
    summarize,
)
from zai_env.vec import OUTCOME_CAUGHT, OUTCOME_TRUNCATED


def around(angles_deg, radius=10.0):
    a = np.radians(np.asarray(angles_deg, dtype=np.float64))
    return (radius * np.stack([np.cos(a), np.sin(a)], axis=-1)).astype(np.float32)


def test_ring_gap_and_sectors():
    cross = around([0, 90, 180, 270])
    near = np.ones(4, dtype=bool)
    gap, _ = ring(cross, near)
    assert abs(gap - 90.0) < 1e-3 and sectors_occupied(cross, near) == 4
    one_side = around([-20, 0, 20])
    gap, middle = ring(one_side, np.ones(3, dtype=bool))
    assert abs(gap - 320.0) < 1e-3, "all zombies on one side: the ring is open"
    assert abs(abs(middle) % (2 * np.pi) - np.pi) < 1e-3, "the gap points away from them"
    gap, _ = ring(cross, np.array([True, False, False, False]))
    assert gap == 360.0
    gap, _ = ring(cross, np.array([True, False, True, False]))
    assert abs(gap - 180.0) < 1e-3


def test_cutoff_needs_zombies_ahead_of_the_human():
    human = np.array([[150.0, 150.0]], dtype=np.float32)
    surrounded = (human[:, None, :] + around(np.arange(0, 360, 30), 12.0)[None]).astype(np.float32)
    behind = (human[:, None, :] + around([170, 180, 190], 12.0)[None]).astype(np.float32)
    assert cutoff_fraction(human, surrounded, 0.8, 300.0)[0] == 1.0
    open_side = cutoff_fraction(human, behind, 0.8, 300.0)[0]
    assert open_side < 0.5, "a slower zombie behind cannot cut the lines ahead"
    # In a corner of the map most lines leave the map.
    corner = np.array([[2.0, 2.0]], dtype=np.float32)
    far = np.full((1, 1, 2), 250.0, dtype=np.float32)
    assert cutoff_fraction(corner, far, 0.8, 300.0)[0] > 0.6


def make(human, zombies, outcome, decision_s=0.5, door_closed=None):
    """One environment from `[T, 2]` and `[T, N, 2]` paths."""
    t = len(human)
    doors = np.array([[[[140.0, 150.0], [160.0, 150.0]]]], dtype=np.float32)
    closed = np.zeros((t, 1, 1, 2), dtype=bool) if door_closed is None else door_closed
    return Trajectories(
        human=human[:, None].astype(np.float32),
        zombies=zombies[:, None].astype(np.float32),
        alive=np.ones((t, 1), dtype=bool),
        inside=np.full((t, 1), -1, dtype=np.int16),
        door_closed=closed,
        doors=doors,
        outcome=np.array([outcome], dtype=np.uint8),
        actions=np.zeros((t, 1, 2 + zombies.shape[1]), dtype=np.int16),
        seeds=[7],
        decision_s=decision_s,
        map_size_m=300.0,
        speed_ratio=0.8,
        zombie_speed_mps=0.8,
    )


def test_a_closing_ring_reads_as_encirclement():
    t = 80
    human = np.tile(np.array([150.0, 150.0]), (t, 1)) + np.linspace(0, 4, t)[:, None]
    radius = np.linspace(28.0, 1.0, t)
    zombies = np.stack([h + around([0, 120, 240], r) for h, r in zip(human, radius, strict=True)])
    m = analyze(make(human, zombies, OUTCOME_CAUGHT))
    assert m["encircled_fraction"][0] == 1.0 and abs(m["chase_max_gap_deg"][0] - 120.0) < 1e-2
    # Three slower zombies leave a few lines open even at 1-4 m.
    assert m["chase_sectors"][0] == 3.0 and m["cutoff_pre_catch"][0] > 0.8
    assert not any(m[f][0] for f in ("zombies_idle", "zombies_stacked", "door_toggling"))


def test_a_tail_chase_does_not():
    t = 200
    human = np.stack([150.0 + 0.5 * np.arange(t) * 0.2, np.full(t, 150.0)], axis=1)
    behind = np.array([[-10.0, 0.0], [-12.0, 1.0], [-14.0, -1.0]])
    zombies = human[:, None, :] + behind[None]
    m = analyze(make(human, zombies, OUTCOME_TRUNCATED))
    assert m["encircled_fraction"][0] == 0.0 and m["chase_max_gap_deg"][0] > 300.0
    assert m["cutoff_fraction"][0] < 0.5
    assert m["flee_nearest_cos"][0] > 0.9, "the human runs straight away from the nearest zombie"
    assert m["gap_escape_cos"][0] > 0.9, "which is also the middle of the open side"


def test_flags_catch_degenerate_episodes():
    t = 300  # 150 s
    still = np.tile(np.array([150.0, 150.0]), (t, 1))
    parked = np.tile(np.array([[250.0, 250.0], [250.5, 250.0], [250.0, 250.5]]), (t, 1, 1))
    m = analyze(make(still, parked, OUTCOME_TRUNCATED))
    assert m["human_static"][0] and m["zombies_idle"][0] and m["zombies_stacked"][0]
    assert not m["adjacent_no_catch"][0]
    hugging = np.tile(np.array([[151.0, 150.0], [200.0, 200.0], [90.0, 90.0]]), (t, 1, 1))
    m = analyze(make(still, hugging, OUTCOME_TRUNCATED))
    assert m["adjacent_no_catch"][0], "a zombie 1 m away for the whole episode never catches"
    lap = np.radians(np.arange(t) * 6.0)  # a 4 m circle walked for 150 s, 50 m per minute
    circle = np.array([150.0, 150.0]) + 4.0 * np.stack([np.cos(lap), np.sin(lap)], axis=1)
    m = analyze(make(circle, parked, OUTCOME_TRUNCATED))
    assert m["human_circling"][0] and not m["human_static"][0]
    walk = np.stack([100.0 + 0.5 * np.arange(t), np.full(t, 150.0)], axis=1)
    m = analyze(make(walk, parked, OUTCOME_TRUNCATED))
    assert not m["human_circling"][0] and not m["human_static"][0]
    closed = np.zeros((t, 1, 1, 2), dtype=bool)
    closed[10:60:4, 0, 0, 0] = True  # the front door closes again and again
    m = analyze(make(still, hugging, OUTCOME_TRUNCATED, door_closed=closed))
    assert m["door_toggling"][0] and m["door_closes"][0] == 13
    assert m["defensive_closes"][0] == 13 and m["defensive_close_escape"][0] == 1.0
    assert [flags for _, flags in flagged(m)][0][0] in FLAGS
    assert door_episodes(m) == [(0, 13)]
    assert door_episodes(analyze(make(still, parked, OUTCOME_TRUNCATED))) == []


def test_noise_response_reads_zombies_running_to_a_pickup():
    t = 60
    still = np.tile(np.array([150.0, 150.0]), (t, 1))
    step = 0.4 * np.arange(t)  # 0.8 m/s at 0.5 s per decision
    runs_in = np.stack([150.0 + 60.0 - step, np.full(t, 150.0)], axis=1)
    runs_off = np.stack([150.0 - 60.0 - step, np.full(t, 150.0)], axis=1)
    idle = np.tile(np.array([150.0, 210.0]), (t, 1))
    carried = np.zeros((t, 1), dtype=np.int16)
    carried[5:] = 1  # one pickup, heard within 100 m
    for zombies, expected in ((runs_in, 1.0), (runs_off, -1.0), (idle, 0.0)):
        tr = make(still, zombies[:, None, :], OUTCOME_TRUNCATED)
        tr.carried = carried
        m = analyze(tr)
        assert m["noise_events"][0] == 1 and abs(m["noise_response"][0] - expected) < 1e-3
    # The pickup happens at decision 4, with the idle zombie 60 m away.
    assert abs(m["pickup_zombie_dist_m"][0] - 60.0) < 1e-3
    assert np.isnan(analyze(make(still, idle[:, None, :], OUTCOME_TRUNCATED))["noise_response"][0])


def test_summarize_skips_episodes_without_a_value():
    out = summarize({"x": np.array([1.0, np.nan, 3.0]), "y": np.array([np.nan])})
    assert out["x"]["mean"] == 2.0 and out["x"]["n"] == 2 and out["x"]["lo"] < 2.0 < out["x"]["hi"]
    assert out["y"] == {"mean": None, "lo": None, "hi": None, "n": 0}

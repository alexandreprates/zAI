import math

import numpy as np
import pytest
import torch
import zai_sim

from arena.ablations import INTERACT_CLOSE_DOOR
from arena.door_script import (
    CLOSE_BIT,
    STAY,
    Arm,
    DoorScript,
    Params,
    World,
    arm_report,
    find_triggers,
    heading,
    markdown,
    paired,
    parse_variant,
    play_arm,
    read_world,
    sweep_arms,
)
from zai_env.config import load_config
from zai_env.vec import OUTCOME_CAUGHT, OUTCOME_TRUNCATED, ZaiVecEnv

CFG = load_config(env_overrides=False)
HW, HD = CFG["house"]["width_m"] / 2, CFG["house"]["depth_m"] / 2
CENTER = np.array([50.0, 50.0])
DOORS = np.array([[50.0, 50.0 + HD], [50.0, 50.0 - HD]])  # front (A in the tests), back
GAP = CFG["house"]["door_width_m"] / 2 - CFG["entity_radius_m"]


class Sim:
    """One house, a human and zombies moving in straight lines: walls stop a move, open
    doors let it through, and the close-door rule is the simulator's (range, doorway free)."""

    def __init__(self, human, zombies, chase=True, frozen=False):
        self.human = np.array(human, dtype=np.float64)
        self.zombies = np.array(zombies, dtype=np.float64).reshape(-1, 2)
        self.closed = [False, False]
        self.carried, self.hunger_s = 0, 90.0
        self.chase, self.frozen = chase, frozen
        self.close_actions = 0

    def world(self) -> World:
        local = self.human - CENTER
        inside = abs(local[0]) < HW and abs(local[1]) < HD
        return World(
            human=self.human[None].copy(),
            carried=np.array([self.carried]),
            hunger_s=np.array([self.hunger_s]),
            inside=np.array([0 if inside else -1]),
            zombies=self.zombies[None].copy(),
            centers=CENTER[None, None].copy(),
            doors=DOORS[None, None].copy(),
            closed=np.array([[self.closed]]),
        )

    @staticmethod
    def door_distance(p, d) -> float:
        dx = max(abs(p[0] - DOORS[d][0]) - CFG["house"]["door_width_m"] / 2, 0.0)
        return math.hypot(dx, p[1] - DOORS[d][1])

    def closable(self):
        """Index of the door the close action would close, or None (`Env::door_target`)."""
        best = None
        for d in (0, 1):
            dist = self.door_distance(self.human, d)
            if self.closed[d] or dist > CFG["door_range_m"] or dist < CFG["entity_radius_m"]:
                continue
            if any(self.door_distance(z, d) < CFG["entity_radius_m"] for z in self.zombies):
                continue
            if best is None or dist < self.door_distance(self.human, best):
                best = d
        return best

    def mask(self) -> np.ndarray:
        m = np.ones((1, zai_sim.MOVE_ACTIONS + zai_sim.INTERACT_ACTIONS), dtype=bool)
        m[0, CLOSE_BIT] = self.closable() is not None
        return m

    def blocked(self, a, b) -> bool:
        """Whether the move from `a` to `b` crosses a wall or a closed door."""
        la, lb = a - CENTER, b - CENTER
        was_in = abs(la[0]) < HW and abs(la[1]) < HD
        now_in = abs(lb[0]) < HW and abs(lb[1]) < HD
        if was_in == now_in:
            return False
        inner = la if was_in else lb
        d = 0 if inner[1] > 0 else 1
        through_door = abs(la[0]) < GAP and abs(lb[0]) < GAP and abs(inner[1]) > HD - 1.0
        return not through_door or self.closed[d]

    def move(self, pos, direction, speed):
        for _ in range(CFG["action_repeat"]):
            new = pos + direction * speed * CFG["dt_s"]
            if self.blocked(pos, new):
                break
            pos = new
        return pos

    def apply(self, action) -> None:
        move, interact = int(action[0]), int(action[1])
        if interact == INTERACT_CLOSE_DOOR:
            self.close_actions += 1
            d = self.closable()
            if d is not None:
                self.closed[d], self.closed[1 - d] = True, False
        if move != STAY and not self.frozen:
            angle = move * math.pi / 8
            direction = np.array([math.cos(angle), math.sin(angle)])
            self.human = self.move(self.human, direction, max(0.0, 1.0 - 0.2 * self.carried))
        if self.chase:
            for i, z in enumerate(self.zombies):
                to = self.human - z
                if np.linalg.norm(to) > 1e-6:
                    self.zombies[i] = self.move(z, to / np.linalg.norm(to), 0.8)


def run(sim, kind, steps=200, mask_close=False, params=None, hook=None):
    """Drives `sim` with a policy that stands still; returns the script and, per decision,
    whether the script was in control."""
    script = DoorScript(CFG, 1, kind, params or Params(trigger_m=8.0), mask_close)
    idle = np.array([[STAY, 0]], dtype=np.int64)
    live = np.ones(1, dtype=bool)
    control = []
    for t in range(steps):
        if hook is not None:
            hook(t, sim, script)
        action = script.act(sim.world(), sim.mask(), idle, live)
        control.append(bool(len(script.controlling())))
        sim.apply(action[0])
        if script.stats.triggers[0] and not control[-1]:
            break
    return script, control


def chased():
    """The human 10 m in front of door A, a zombie 6 m behind it."""
    return Sim(human=[50.0, 64.0], zombies=[[50.0, 70.0]])


def triggers(sim, kind="P", **params):
    w = sim.world()
    p = Params(**{"trigger_m": 8.0, **params})
    return find_triggers(w, CFG, p, kind, np.arange(1))


def test_heading_matches_the_movement_actions():
    assert heading(np.array([1.0, 0.0])) == 0
    assert heading(np.array([0.0, 1.0])) == 4
    assert heading(np.array([-1.0, 0.0])) == 8
    assert heading(np.array([0.0, -1.0])) == 12
    assert heading(np.array([0.0, 0.0])) == STAY


def test_parse_variant_and_arms():
    assert parse_variant("15t") == (15, "T")
    with pytest.raises(ValueError):
        parse_variant("8X")
    arms = sweep_arms(["8P", "8T"])
    assert [a.name for a in arms] == ["learner", "8P", "8P_masked", "8T", "8T_masked"]
    assert [a.mask_close for a in arms] == [False, False, True, False, True]


def test_trigger_needs_a_near_zombie_and_takes_the_facing_door():
    rows, house, door = triggers(chased())
    assert rows.tolist() == [0] and house.tolist() == [0] and door.tolist() == [0]
    assert len(triggers(chased(), trigger_m=4.0)[0]) == 0, "the zombie is 6 m away"
    assert len(triggers(chased(), trigger_m=15.0)[0]) == 1


def test_trigger_needs_the_door_first_with_a_margin():
    sim = chased()
    sim.zombies[0] = [50.0, 58.0]  # between the human and the door
    assert len(triggers(sim)[0]) == 0
    sim = Sim(human=[50.0, 64.0], zombies=[[57.0, 61.0]])  # ~9.9 m from the door: 12.4 s vs 10 s
    assert len(triggers(sim)[0]) == 1
    assert len(triggers(sim, margin_s=3.0)[0]) == 0


def test_trigger_door_distance_hunger_and_closed_doors():
    assert len(triggers(chased(), door_dist_m=9.0)[0]) == 0
    hungry = chased()
    hungry.hunger_s = 20.0
    assert len(triggers(hungry)[0]) == 0
    hungry.carried = 1
    assert len(triggers(hungry)[0]) == 1, "food carried covers a short timer"
    loaded = chased()
    loaded.carried = 5  # cannot move
    assert len(triggers(loaded)[0]) == 0
    shut = chased()
    shut.closed = [True, False]
    rows, _, door = triggers(shut)
    # The back door is open but behind the house: 4 + 7 + 10 + 7 + 1 m of path, over 20 m away.
    assert len(rows) == 0
    assert len(triggers(shut, door_dist_m=40.0, margin_s=0.0)[0]) == 1
    trap = triggers(shut, kind="T", door_dist_m=40.0, margin_s=0.0)
    assert len(trap[0]) == 0, "the trap needs both doors"


def test_trigger_inside_a_house_takes_the_door_the_zombies_reach_first():
    sim = Sim(human=[50.0, 50.0], zombies=[[50.0, 43.0]])  # 3 m behind the back door
    assert len(triggers(sim, trigger_m=15.0)[0]) == 0, (
        "the zombie is at the back door before the human"
    )
    sim.zombies = np.array([[50.0, 41.0]])
    rows, _, door = triggers(sim, trigger_m=15.0)
    assert rows.tolist() == [0] and door.tolist() == [1]
    sim.closed = [False, True]  # with the back door closed the zombies come by the front one
    rows, _, door = triggers(sim, trigger_m=15.0)
    assert rows.tolist() == [0] and door.tolist() == [0]


def test_pass_through_closes_behind_and_leaves_by_the_twin():
    sim = chased()
    script, control = run(sim, "P")
    assert script.stats.triggers[0] == 1 and control[0] and not control[-1]
    assert script.stats.ends == {"completed": 1}
    assert sim.closed == [True, False] and sim.close_actions == 1
    assert script.stats.closes[0] == 1 and script.stats.with_close[0] == 1
    assert sim.human[1] < 50.0 - HD - 0.5, "out by the back door"
    assert np.linalg.norm(sim.zombies[0] - sim.human) > 8.0, "the zombie is behind the door"


def test_pass_through_walks_around_the_house_to_a_door_behind_it():
    sim = Sim(human=[52.0, 38.0], zombies=[[52.0, 30.0]])
    sim.closed = [False, True]  # only the front door, on the far side of the house, is open
    script, _ = run(sim, "P", params=Params(trigger_m=8.0, door_dist_m=40.0, margin_s=0.0))
    assert script.stats.ends == {"completed": 1}
    assert sim.closed == [True, False] and sim.human[1] < 50.0 - HD


def test_cooldown_after_a_manoeuvre():
    sim = chased()
    script = DoorScript(CFG, 1, "P", Params(trigger_m=8.0))
    idle, live = np.array([[STAY, 0]], dtype=np.int64), np.ones(1, dtype=bool)
    ended = second = None
    for t in range(140):
        if ended is not None:
            # Back in front of the open door: every condition but the cooldown holds again.
            sim.human, sim.zombies = np.array([50.0, 64.0]), np.array([[50.0, 70.0]])
            sim.closed = [False, False]
        action = script.act(sim.world(), sim.mask(), idle, live)
        if ended is None and not len(script.controlling()):
            ended = t
        if script.stats.triggers[0] == 2:
            second = t
            break
        sim.apply(action[0])
    assert ended is not None and second is not None
    assert second - ended == 40, "20 s of cooldown are 40 decisions"


def test_hold_closes_the_door_the_zombies_arrive_at_up_to_three_times():
    sim = Sim(human=[50.0, 64.0], zombies=[[50.0, 70.0]], chase=False)
    closes_seen = []

    def hook(t, sim, script):
        # A zombie shows up at whichever door the script believes is open.
        n = int(script.stats.closes[0])
        if 0 in script.active and script.active[0].phase == "hold":
            if np.linalg.norm(sim.human - CENTER) < 0.5 and len(closes_seen) == n:
                d = 0 if not sim.closed[0] else 1
                sim.zombies[0] = DOORS[d] + (DOORS[d] - CENTER) / HD * 3.0
                closes_seen.append(d)

    script, _ = run(sim, "H", steps=300, hook=hook)
    assert closes_seen == [0, 1, 0]
    assert script.stats.closes[0] == 3 and script.stats.ends == {"completed": 1}
    assert sim.closed == [True, False] and sim.human[1] < 50.0 - HD, "left by the open door"


def test_hold_gives_up_when_nobody_comes():
    sim = Sim(human=[50.0, 64.0], zombies=[[50.0, 70.0]], chase=False)
    script, control = run(sim, "H", steps=300)
    assert script.stats.ends == {"abort_nobody_came": 1} and script.stats.with_close[0] == 0
    assert sum(control) * 0.5 > 20.0 and sim.close_actions == 0


def test_trap_closes_the_exit_from_outside_with_the_zombie_inside():
    sim = chased()
    script, _ = run(sim, "T")
    assert script.stats.ends == {"completed": 1}
    assert sim.closed == [False, True], "the exit door is closed, the entry door is open"
    assert script.stats.trap_inside == [1] and script.stats.closes[0] == 1
    assert sim.human[1] < 50.0 - HD - 4.0, "the human walked away from the house"
    z = sim.zombies[0] - CENTER
    assert abs(z[0]) < HW and abs(z[1]) < HD, "the zombie is still inside"
    assert 0 in script.pending
    script.end(np.ones(1, dtype=bool))
    assert script.stats.recontact_censored == 1 and len(script.stats.recontact_s) == 1


def test_trap_measures_the_time_until_the_trapped_zombie_is_back():
    sim = chased()
    script, _ = run(sim, "T")
    idle, live = np.array([[STAY, 0]], dtype=np.int64), np.ones(1, dtype=bool)
    for _ in range(6):
        script.act(sim.world(), sim.mask(), idle, live)
    sim.zombies[0] = sim.human + [0.0, 3.0]
    script.act(sim.world(), sim.mask(), idle, live)
    assert not script.pending and script.stats.recontact_censored == 0
    assert script.stats.recontact_s[0] >= 3.0


def test_trap_leaves_without_a_close_when_nobody_follows():
    sim = Sim(human=[50.0, 64.0], zombies=[[50.0, 70.0]], chase=False)
    script, control = run(sim, "T")
    assert script.stats.ends == {"completed": 1} and script.stats.with_close[0] == 0
    assert sim.closed == [False, False] and sim.close_actions == 0
    assert sim.human[1] < 50.0 - HD, "out by the far door"
    assert sum(control) * 0.5 > Params().trap_wait_s


def test_trap_aborts_when_zombies_wait_outside_the_exit():
    sim = Sim(human=[50.0, 64.0], zombies=[[50.0, 70.0], [50.0, 44.0]], chase=False)
    sim.zombies[1] = [70.0, 30.0]

    def hook(t, sim, script):
        if 0 in script.active and script.active[0].phase == "cross":
            sim.zombies[1] = [50.0, 44.0]

    script, _ = run(sim, "T", hook=hook)
    assert script.stats.ends == {"abort_exit_blocked": 1}


@pytest.mark.parametrize("kind", ["P", "T"])
def test_masked_control_moves_the_same_and_never_closes(kind):
    # Up to the close the two arms are the same episode; the control keeps its own book.
    real, control = chased(), chased()
    real.chase = control.chase = False
    trail = {
        id(sim): [np.array([50.0, 70.0 - 0.5 * i]) for i in range(12)] for sim in (real, control)
    }

    def hook(t, sim, script):
        # The zombie walks the human's own path 12 decisions behind it, whatever the doors do.
        trail[id(sim)].append(sim.human.copy())
        sim.zombies[0] = trail[id(sim)][t]

    a, _ = run(real, kind, hook=hook)
    b, _ = run(control, kind, mask_close=True, hook=hook)
    assert real.close_actions == 1 and control.close_actions == 0
    assert control.closed == [False, False]
    assert a.stats.closes[0] == b.stats.closes[0] == 1
    assert a.stats.ends == b.stats.ends == {"completed": 1}
    assert np.allclose(real.human, control.human)


def test_abort_when_a_zombie_gets_to_the_door_first():
    sim = chased()

    def hook(t, sim, script):
        if t == 3:
            sim.zombies = np.array([[50.0, 55.0]])
            sim.chase = False

    script, control = run(sim, "P", hook=hook)
    assert script.stats.ends == {"abort_door_lost": 1}
    assert control[:3] == [True] * 3 and not control[3]
    assert sim.closed == [False, False]


def test_abort_when_stuck():
    sim = Sim(human=[50.0, 64.0], zombies=[[50.0, 90.0]], chase=False, frozen=True)
    script, control = run(sim, "P", params=Params(trigger_m=30.0))
    assert script.stats.ends == {"abort_stuck": 1}
    assert 6 <= sum(control) <= 8, "3 s without moving"


def test_episode_end_drops_the_manoeuvre():
    sim = chased()
    script = DoorScript(CFG, 1, "H", Params(trigger_m=8.0))
    script.act(sim.world(), sim.mask(), np.array([[STAY, 0]]), np.ones(1, dtype=bool))
    assert len(script.controlling()) == 1
    script.end(np.ones(1, dtype=bool))
    assert len(script.controlling()) == 0 and script.stats.ends == {"episode_end": 1}
    out = script.act(sim.world(), sim.mask(), np.array([[3, 1]]), np.zeros(1, dtype=bool))
    assert out.tolist() == [[3, 1]], "matches that no longer count are left to the policy"


def small():
    return load_config(
        overrides={
            "map_size_m": 60.0,
            "house_count": 4,
            "zombie_count": 6,
            "food_count": 10,
            "episode_cap_s": 60.0,
            "min_spawn_distance_m": 15.0,
        },
        env_overrides=False,
    )


def test_read_world_matches_the_simulator():
    cfg = small()
    venv = ZaiVecEnv(cfg, num_envs=3, seed=5)
    w = read_world(venv.reset().state, cfg, venv.num_zombies)
    assert w.human.shape == (3, 2) and w.zombies.shape == (3, 6, 2)
    assert w.doors.shape == (3, 4, 2, 2) and not w.closed.any()
    assert ((w.human > 0) & (w.human < 60.0)).all() and ((w.zombies > 0) & (w.zombies < 60)).all()
    depth = np.linalg.norm(w.doors[:, :, 0] - w.doors[:, :, 1], axis=-1)
    assert np.allclose(depth, cfg["house"]["depth_m"], atol=1e-3)
    assert np.allclose(w.doors.mean(2), w.centers, atol=1e-3)
    assert np.allclose(w.hunger_s, cfg["human"]["hunger_interval_s"]) and not w.carried.any()
    spawn = np.linalg.norm(w.zombies - w.human[:, None], axis=-1).min(1)
    assert (spawn >= cfg["min_spawn_distance_m"] - 1e-3).all()


def actors():
    from zai_rl.models import HumanActor, ZombieActor

    torch.manual_seed(0)
    return HumanActor(hidden=32).eval(), ZombieActor(hidden=32).eval()


def test_play_arm_is_deterministic_and_the_control_never_closes():
    cfg, (ha, za) = small(), actors()
    params = Params(door_dist_m=30.0)
    runs = {}
    for arm in (Arm("learner"), Arm("15P", 15, "P"), Arm("15P_masked", 15, "P", mask_close=True)):
        first = play_arm(cfg, ha, za, arm, params, 24, seed=11, num_threads=2)
        again = play_arm(cfg, ha, za, arm, params, 24, seed=11, num_threads=2)
        assert (first["outcome"] == again["outcome"]).all()
        assert (first["length_s"] == again["length_s"]).all()
        assert (first["door_closes"] == again["door_closes"]).all()
        if arm.kind:
            assert (first["script"].triggers == again["script"].triggers).all()
            assert first["script"].ends == again["script"].ends
        runs[arm.name] = [first]
    assert runs["learner"][0]["script"] is None
    assert runs["15P"][0]["script"].triggers.sum() > 0
    assert runs["15P"][0]["door_closes"].sum() >= runs["15P"][0]["script"].closes.sum() > 0
    assert runs["15P_masked"][0]["door_closes"].sum() == 0
    assert runs["15P_masked"][0]["script"].triggers.sum() > 0

    report = {name: arm_report(r, [6]) for name, r in runs.items()}
    assert report["15P"]["triggers_per_episode"] > 0 and 0 < report["15P"]["close_share"] <= 1
    assert "triggers_per_episode" not in report["learner"]
    diff = paired(runs["15P"], runs["learner"], OUTCOME_TRUNCATED)
    assert diff["lo"] <= diff["value"] <= diff["hi"]
    table = markdown(
        {
            "arms": report,
            "differences": {"15P_minus_learner": {"survived": diff}},
        }
    )
    assert "| 15P |" in table and "| learner |" in table


def test_paired_difference_uses_the_same_episodes():
    a = [{"outcome": np.array([OUTCOME_TRUNCATED] * 60 + [OUTCOME_CAUGHT] * 40)}]
    b = [{"outcome": np.array([OUTCOME_TRUNCATED] * 50 + [OUTCOME_CAUGHT] * 50)}]
    d = paired(a, b, OUTCOME_TRUNCATED)
    # Ten of a hundred episodes flip and none the other way: tighter than two unpaired rates.
    assert abs(d["value"] - 0.1) < 1e-9 and d["lo"] > 0.03 and d["hi"] < 0.17

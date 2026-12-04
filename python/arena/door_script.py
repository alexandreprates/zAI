"""Scripted door manoeuvres on top of the league's human (criterion H3, docs/ARCHITECTURE.md
4.10.2): do doors have any value under the current rules?

The learned human almost never closes a door and a PPO best response did not explore the
action either (`arena.door_probe`), so the behaviour is forced: the league's latest human
plays its latest frozen zombies, and a scripted override takes the human's action when a
trigger fires and hands control back when the manoeuvre ends. The recurrent policy is stepped
on every observation, so its memory stays consistent. The override reads positions, doors,
food carried and the hunger timer from the privileged global state (`VecObs.state`, through
`zai_env.layout.STATE`) and the "a door can be closed now" bit from the env's action mask.

Trigger (all of): nearest zombie within X m; an open door within `--door-dist` that the human
reaches at least `--margin-s` before any zombie (human: path around the house at its current
speed; zombies: straight line); hunger timer of at least 30 s or food carried; 20 s after the
previous manoeuvre ended. Outside a house the nearest such door is taken, inside one the door
of that house the zombies reach first.

Manoeuvres (door A is the door of the trigger, B its twin; closing a door opens the twin):

- **P, pass through:** enter by A, close A from inside, leave by B.
- **H, hold:** enter by A and wait at the centre; when a zombie is within 4 m of an open door
  walk to it and close it; after the third close, or 20 s with nobody at the open door after a
  close, leave by the open door. Leaves at once when a zombie is inside the house.
- **T, trap:** enter by A, cross to B and wait inside it until a zombie is inside the house
  (at most `--trap-wait-s`, and leaving earlier when a zombie is within `--trap-min-gap-m`),
  step out through B and close B from outside with the zombies inside, then walk away from the
  house. If nobody is inside when the human is out, it leaves without closing.

A manoeuvre is aborted (control released, cooldown started) when a zombie would now reach
door A first, when the human does not move for 3 s, when a close stays blocked, or when
zombies wait outside B (T). Each variant (X and manoeuvre, e.g. `8P`) also runs as a control
with the close-door action masked for the script and the policy: the same movement logic,
with the script keeping its own book of which door it would have closed.

    python -m arena.door_script --run-id ID [--variants 8P,8T] [--episodes-per-count 1024]
    python -m arena.door_script --run-id ID --confirm --variant 8P [--door-close-radius 20]

Every arm plays the same seeds and each environment draws its own random numbers, so an arm
and its control are the same episode until the first close. Writes `door_script.json`
(`door_script_confirm.json` with `--confirm`) into the league directory and prints a
markdown table.
"""

import argparse
import json
import logging
import math
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zai_sim

from zai_env.config import deep_merge, load_config
from zai_env.layout import FAR_M, OBS_VERSION, STATE, STATS
from zai_env.vec import OUTCOME_CAUGHT, OUTCOME_STARVED, OUTCOME_TRUNCATED, ZaiVecEnv

from .ablations import INTERACT_CLOSE_DOOR
from .stats import wilson
from .trajectory import CARRIED_CAP, league_entries, summarize

log = logging.getLogger("arena.door_script")

MOVE = zai_sim.MOVE_ACTIONS
STAY = MOVE - 1
CLOSE_BIT = MOVE + INTERACT_CLOSE_DOOR
KINDS = ("P", "H", "T")
TRIGGER_M = (4, 8, 15)
OUT_M = 1.0  # waypoint outside a door, from its wall
IN_M = 1.0  # waypoint inside a door
CORNER_M = 1.0  # clearance of the waypoints around a house's corners
AWAY_M = 6.0  # where the trap manoeuvre ends, outside door B
ARRIVE_M = 0.35  # a waypoint is reached within this distance
CLEAR_M = 0.35  # the human is past a door when this far from its wall (entity radius 0.3)
STUCK_M = 0.05  # less than this per decision is not moving
SWEEP_SEED = 4242  # the seeds of the other arena tools
CONFIRM_SEED = 90210


@dataclass(frozen=True)
class Params:
    trigger_m: float = 8.0
    door_dist_m: float = 20.0
    margin_s: float = 2.0
    hunger_s: float = 30.0  # hunger timer needed to start a manoeuvre without food carried
    cooldown_s: float = 20.0
    stuck_s: float = 3.0
    hold_near_m: float = 4.0  # a zombie this close to a door is at it
    hold_wait_s: float = 20.0
    hold_closes: int = 3
    hold_hunger_s: float = 15.0  # the hold ends when the timer is below this without food
    close_wait_s: float = 5.0  # a close that is blocked for this long is given up
    trap_wait_s: float = 8.0
    trap_min_gap_m: float = 2.5
    trap_min_zombies: int = 1
    recontact_m: float = 4.0


@dataclass
class World:
    """What the script reads of `E` matches, in meters and seconds."""

    human: np.ndarray  # float64 [E, 2]
    carried: np.ndarray  # int64 [E] (capped at 5, where the human cannot move)
    hunger_s: np.ndarray  # float64 [E], time left on the hunger timer
    inside: np.ndarray  # int64 [E], house the human is in, -1 outside
    zombies: np.ndarray  # float64 [E, N, 2]
    centers: np.ndarray  # float64 [E, H, 2]
    doors: np.ndarray  # float64 [E, H, 2, 2], front and back door centres
    closed: np.ndarray  # bool [E, H, 2]


def read_world(state: np.ndarray, config: dict[str, Any], num_zombies: int) -> World:
    """The script's view of the global state vectors `[E, STATE_DIM]`."""
    s = state.astype(np.float64)
    houses = config["house_count"]

    def cols(block: str, *names: str) -> np.ndarray:
        return np.stack([STATE.field(s, block, n) for n in names], axis=-1)

    flags = cols("human", *[f"house_{i}" for i in range(houses)])[:, 0] if houses else None
    inside = np.full(len(s), -1, dtype=np.int64)
    if flags is not None:
        inside = np.where(flags.max(1) > 0.5, flags.argmax(1), -1)
    front = cols("houses", "front_x", "front_y")[:, :houses] * FAR_M
    back = cols("houses", "back_x", "back_y")[:, :houses] * FAR_M
    return World(
        human=cols("human", "x", "y")[:, 0] * FAR_M,
        carried=np.rint(STATE.scalar(s, "human", "carried") * CARRIED_CAP).astype(np.int64),
        hunger_s=STATE.scalar(s, "human", "hunger") * config["human"]["hunger_interval_s"],
        inside=inside,
        zombies=cols("zombies", "x", "y")[:, :num_zombies] * FAR_M,
        centers=cols("houses", "x", "y")[:, :houses] * FAR_M,
        doors=np.stack([front, back], axis=2),
        closed=cols("houses", "front_closed", "back_closed")[:, :houses] > 0.5,
    )


def human_speed(config: dict[str, Any], carried: np.ndarray | int) -> np.ndarray:
    h = config["human"]
    return h["base_speed_mps"] * np.maximum(0.0, 1.0 - h["speed_penalty_per_food"] * carried)


def heading(delta: np.ndarray) -> int:
    """Nearest of the 16 movement actions (`zai_rl.bots.common.direction_to_action`)."""
    if delta[0] == 0.0 and delta[1] == 0.0:
        return STAY
    return int(round(math.atan2(delta[1], delta[0]) / (math.pi / 8))) % 16


def find_triggers(
    world: World, config: dict[str, Any], p: Params, kind: str, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which of the environments `rows` (indices, not in a manoeuvre and past the cooldown)
    start a manoeuvre now: `(rows that trigger, house, door)`."""
    empty = np.zeros(0, dtype=np.int64)
    if not len(rows) or not config["house_count"] or world.zombies.shape[1] == 0:
        return empty, empty, empty
    human, zombies = world.human[rows], world.zombies[rows]
    nearest = np.linalg.norm(zombies - human[:, None], axis=-1).min(1)
    speed = human_speed(config, world.carried[rows])
    fed = (world.hunger_s[rows] >= p.hunger_s) | (world.carried[rows] >= 1)
    keep = (nearest <= p.trigger_m) & fed & (speed > 0)
    rows, human, zombies, speed = rows[keep], human[keep], zombies[keep], speed[keep]
    if not len(rows):
        return empty, empty, empty
    centers, doors, closed = world.centers[rows], world.doors[rows], world.closed[rows]
    inside = world.inside[rows]
    hw, hd = config["house"]["width_m"] / 2, config["house"]["depth_m"] / 2

    # The human in each door's frame: y along the door's outward normal, x along its wall.
    normal = (doors - centers[:, :, None]) / hd  # [R, H, 2, 2]
    rel = human[:, None, None, :] - centers[:, :, None, :]
    y = (rel * normal).sum(-1)
    x = rel[..., 0] * -normal[..., 1] + rel[..., 1] * normal[..., 0]
    side = np.where(x >= 0, 1.0, -1.0)
    tangent = np.stack([-normal[..., 1], normal[..., 0]], axis=-1)
    outer = doors + normal * OUT_M
    front = doors + normal * CORNER_M + tangent * (side * (hw + CORNER_M))[..., None]
    back = front - normal * (2 * hd + 2 * CORNER_M)

    def dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.linalg.norm(a - b, axis=-1)

    here = human[:, None, None, :]
    direct = dist(here, doors)
    via_front = dist(here, front) + (hw + CORNER_M) + OUT_M
    via_back = dist(here, back) + 2 * hd + 2 * CORNER_M + (hw + CORNER_M) + OUT_M
    path = np.where(
        y >= hd, dist(here, outer) + OUT_M, np.where(np.abs(x) >= hw, via_front, via_back)
    )
    own = inside[:, None] == np.arange(doors.shape[1])[None, :]  # [R, H]
    path = np.where(own[:, :, None], direct, path)
    t_human = path / speed[:, None, None]
    t_zombie = (
        np.linalg.norm(zombies[:, :, None, None, :] - doors[:, None], axis=-1).min(1)
        / config["zombie"]["speed_mps"]
    )
    ok = ~closed & (direct <= p.door_dist_m) & (t_zombie - t_human >= p.margin_s)
    # Inside a house only the open door of that house the zombies reach first.
    arrival = np.where(~closed & own[:, :, None], t_zombie, np.inf)
    first = arrival == arrival.min(axis=(1, 2), keepdims=True)
    ok &= (inside < 0)[:, None, None] | (own[:, :, None] & first)
    if kind == "T":  # the trap needs both doors open: in by one, out by the other
        ok &= ~closed.any(-1, keepdims=True)
    cost = np.where(ok, t_human, np.inf).reshape(len(rows), -1)  # the door reached soonest
    best = cost.argmin(1)
    hit = np.isfinite(cost[np.arange(len(rows)), best])
    return rows[hit], best[hit] // 2, best[hit] % 2


class Manoeuvre:
    """One manoeuvre of one match: a small state machine fed once per decision."""

    def __init__(
        self,
        kind: str,
        config: dict[str, Any],
        params: Params,
        human: np.ndarray,
        center: np.ndarray,
        doors: np.ndarray,
        closed: np.ndarray,
        door: int,
        inside: bool,
    ):
        self.kind, self.cfg, self.p = kind, config, params
        self.center = center
        self.hw, self.hd = config["house"]["width_m"] / 2, config["house"]["depth_m"] / 2
        self.n0 = (doors[0] - center) / self.hd
        self.t = np.array([-self.n0[1], self.n0[0]])
        self.dt = config["dt_s"] * config["action_repeat"]
        self.a, self.b = door, 1 - door
        self.closed = [bool(closed[0]), bool(closed[1])]  # the script's own book of the doors
        self.closes = 0
        self.steps = 0
        self.timer = 0
        self.stuck = 0
        self.last: np.ndarray | None = None
        self.moving = False
        self.watch = door
        self.done: str | None = None  # "completed" or the reason of the abort
        self.trap_inside: list[int] = []  # zombies inside the house at each close
        self.trapped: np.ndarray | None = None  # ... and which ones, at the last close
        self.just_closed = False
        self.events: list[str] = []  # what happened, for the report
        self.route: list[np.ndarray] = []
        self.entering = not inside  # still outside door A
        if inside:
            self._entered()
        else:
            self.phase = "approach"
            x, y = self.local(human, self.a)
            s = 1.0 if x >= 0 else -1.0
            if y < self.hd and abs(x) < self.hw:  # behind the house
                self.route.append(self.point(self.a, s * (self.hw + CORNER_M), -self.hd - CORNER_M))
            if y < self.hd:
                self.route.append(self.point(self.a, s * (self.hw + CORNER_M), self.hd + CORNER_M))
            self.route += [self.outer(self.a), self.inner(self.a)]

    # Geometry in the frame of door `d`: y along its outward normal from the house centre.
    def normal(self, d: int) -> np.ndarray:
        return self.n0 if d == 0 else -self.n0

    def local(self, p: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
        rel = p - self.center
        return rel @ self.t, rel @ self.normal(d)

    def point(self, d: int, x: float, y: float) -> np.ndarray:
        return self.center + self.t * x + self.normal(d) * y

    def inner(self, d: int) -> np.ndarray:
        return self.point(d, 0.0, self.hd - IN_M)

    def outer(self, d: int) -> np.ndarray:
        return self.point(d, 0.0, self.hd + OUT_M)

    def door(self, d: int) -> np.ndarray:
        return self.point(d, 0.0, self.hd)

    def in_house(self, p: np.ndarray) -> np.ndarray:
        x, y = self.local(p, 0)
        return (np.abs(x) < self.hw) & (np.abs(y) < self.hd)

    # Steps.
    def _entered(self) -> None:
        """The human is inside by door A (or was inside when the trigger fired)."""
        self.entering = False
        self.timer = 0
        if self.kind == "P":
            self.phase = "pass"
            self.route = [self.inner(self.a)]  # get in range of A first
        elif self.kind == "H":
            self.phase, self.route = "hold", [self.center]
        else:
            self.phase, self.route = "cross", [self.inner(self.b)]

    def _close(self, d: int) -> None:
        self.closed[d], self.closed[1 - d] = True, False
        self.closes += 1
        self.just_closed = True

    def _leave(self, d: int) -> None:
        self.phase, self.route = "leave", [self.inner(d), self.outer(d)]

    def _follow(self, human: np.ndarray) -> int:
        while self.route and np.linalg.norm(self.route[0] - human) < ARRIVE_M:
            self.route.pop(0)
        return heading(self.route[0] - human) if self.route else STAY

    def step(
        self, human: np.ndarray, zombies: np.ndarray, can_close: bool, carried: int, hunger_s: float
    ) -> tuple[int, bool]:
        """The human's movement action and whether it closes a door at this decision. When
        `done` is set afterwards the manoeuvre is over and the action is not used."""
        p = self.p
        self.steps += 1
        self.just_closed = False
        if self.moving and self.last is not None:
            still = np.linalg.norm(human - self.last) < STUCK_M
            self.stuck = self.stuck + 1 if still else 0
            if self.stuck * self.dt >= p.stuck_s:
                self.done = "abort_stuck"
                return STAY, False
        self.last = human.copy()
        close = False
        inside = bool(self.in_house(human))
        z_in = self.in_house(zombies) if len(zombies) else np.zeros(0, dtype=bool)

        def at_door(d: int) -> float:
            return (
                float(np.linalg.norm(zombies - self.door(d), axis=-1).min())
                if len(zombies)
                else np.inf
            )

        if self.phase == "approach":
            move = self._follow(human)
            if len(self.route) <= 1 and inside:
                self._entered()
            elif self.entering and len(self.route) >= 2:
                # Still outside: is door A still reached first?
                pts = [human, *self.route[:-1]]
                left = (
                    sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:], strict=False)) + OUT_M
                )
                speed = float(human_speed(self.cfg, carried))
                if speed <= 0 or at_door(self.a) / self.cfg["zombie"]["speed_mps"] < left / speed:
                    self.done = "abort_door_lost"
                    return STAY, False
            if self.phase == "approach":
                self.moving = move != STAY
                return move, False

        if self.phase == "pass":
            # Close A from inside as soon as it is in range, then out by B.
            y = self.local(human, self.a)[1]
            if inside and 0 < y < self.hd - CLEAR_M and can_close:
                self._close(self.a)
                close = True
                self._leave(self.b)
            elif np.linalg.norm(self.inner(self.a) - human) < ARRIVE_M:
                self.timer += 1  # at A's inner waypoint, waiting for the doorway to clear
                if self.timer * self.dt > 1.0:
                    if self.closed[self.b]:
                        self.done = "abort_close_blocked"
                        return STAY, False
                    self.events.append("doorway_blocked")
                    self._leave(self.b)  # a zombie stands in the doorway: through without a close

        elif self.phase == "hold":
            open_doors = [d for d in (0, 1) if not self.closed[d]]
            threat = [d for d in open_doors if at_door(d) <= p.hold_near_m]
            self.timer += 1
            if z_in.any():
                self.events.append("zombie_got_in")
                self._leave(max(open_doors, key=at_door))
            elif hunger_s < p.hold_hunger_s and carried == 0:
                self.done = "abort_hunger"
                return STAY, False
            elif threat:
                self.watch = min(threat, key=at_door)
                self.phase, self.route, self.timer = "close", [self.inner(self.watch)], 0
            elif self.timer * self.dt > p.hold_wait_s:
                if self.closes == 0:
                    self.done = "abort_nobody_came"
                    return STAY, False
                self.events.append("quiet_after_close")
                self._leave(open_doors[0])

        if self.phase == "close":
            y = self.local(human, self.watch)[1]
            self.timer += 1
            if inside and 0 < y < self.hd - CLEAR_M and can_close:
                self._close(self.watch)
                close = True
                if self.closes >= p.hold_closes:
                    self._leave(1 - self.watch)
                else:
                    self.phase, self.route, self.timer = "hold", [self.center], 0
            elif self.timer * self.dt > p.close_wait_s:
                if self.closed[1 - self.watch]:
                    self.done = "abort_close_blocked"
                    return STAY, False
                self.events.append("doorway_blocked")
                self._leave(1 - self.watch)

        elif self.phase in ("cross", "wait", "out"):
            outside_b = ~z_in & (
                np.linalg.norm(zombies - self.door(self.b), axis=-1) <= p.hold_near_m
            )
            if self.phase != "out" and outside_b.any():
                self.done = "abort_exit_blocked"
                return STAY, False
            if self.phase == "cross" and np.linalg.norm(self.inner(self.b) - human) < ARRIVE_M:
                self.phase, self.timer = "wait", 0
            if self.phase == "wait":
                gap = (
                    float(np.linalg.norm(zombies - human, axis=-1).min())
                    if len(zombies)
                    else np.inf
                )
                self.timer += 1
                why = (
                    "wait_zombie_inside"
                    if z_in.sum() >= p.trap_min_zombies
                    else "wait_zombie_close"
                    if gap <= p.trap_min_gap_m
                    else "wait_timeout"
                    if self.timer * self.dt > p.trap_wait_s
                    else None
                )
                if why:
                    self.events.append(why)
                    away = self.point(self.b, 0.0, self.hd + AWAY_M)
                    self.phase, self.route = "out", [self.outer(self.b), away]
            if self.phase == "out":
                y = self.local(human, self.b)[1]
                trapped = z_in.sum() >= p.trap_min_zombies
                if not self.closed[self.b] and trapped and y > self.hd + CLEAR_M and can_close:
                    self._close(self.b)
                    close = True
                    self.trap_inside.append(int(z_in.sum()))
                    self.trapped = np.nonzero(z_in)[0]
                reached = len(self.route) < 2 or np.linalg.norm(self.route[0] - human) < ARRIVE_M
                if reached and not self.closed[self.b] and not trapped:
                    self.events.append("out_nobody_inside")
                    self.done = "completed"  # nobody followed: out by B without a close
                    return STAY, False

        move = self._follow(human)
        if self.phase in ("leave", "out") and not self.route:
            if self.phase == "out" and not self.closed[self.b]:
                self.events.append("out_close_blocked")
            self.done = "completed"
        self.moving = move != STAY
        return move, close


@dataclass
class ScriptStats:
    """Per-episode counters `[E]` and per-manoeuvre records of the first episode of each env."""

    triggers: np.ndarray
    closes: np.ndarray  # closes the script made (kept on its book in the masked control)
    with_close: np.ndarray  # manoeuvres with at least one close
    ends: Counter = field(default_factory=Counter)
    events: Counter = field(default_factory=Counter)
    duration_s: list[float] = field(default_factory=list)
    trap_inside: list[int] = field(default_factory=list)
    recontact_s: list[float] = field(default_factory=list)
    recontact_censored: int = 0


class DoorScript:
    """The scripted override of one arm: `act` replaces the policy's action in the matches
    that are in a manoeuvre. With `mask_close` it never sends the close-door action."""

    def __init__(
        self,
        config: dict[str, Any],
        num_envs: int,
        kind: str,
        params: Params,
        mask_close: bool = False,
    ):
        self.cfg, self.kind, self.p, self.mask_close = config, kind, params, mask_close
        self.dt = config["dt_s"] * config["action_repeat"]
        self.active: dict[int, Manoeuvre] = {}
        self.step_index = np.zeros(num_envs, dtype=np.int64)
        self.ready_at = np.zeros(num_envs, dtype=np.int64)
        self.pending: dict[int, tuple[np.ndarray, int]] = {}  # trapped zombies, decision
        zeros = lambda: np.zeros(num_envs, dtype=np.int64)  # noqa: E731
        self.stats = ScriptStats(zeros(), zeros(), zeros())

    def controlling(self) -> np.ndarray:
        return np.array(sorted(self.active), dtype=np.int64)

    def _finish(self, e: int, m: Manoeuvre) -> None:
        del self.active[e]
        self.ready_at[e] = self.step_index[e] + round(self.p.cooldown_s / self.dt)
        self.stats.ends[m.done] += 1
        self.stats.events.update(m.events)
        self.stats.duration_s.append(m.steps * self.dt)
        self.stats.with_close[e] += m.closes > 0
        self.stats.trap_inside += m.trap_inside

    def _settle(self, e: int, censored: bool) -> None:
        _, since = self.pending.pop(e)
        self.stats.recontact_s.append(float(self.step_index[e] - since) * self.dt)
        self.stats.recontact_censored += censored

    def _advance(
        self, e: int, m: Manoeuvre, world: World, mask: np.ndarray, out: np.ndarray
    ) -> None:
        move, close = m.step(
            world.human[e],
            world.zombies[e],
            bool(mask[e, CLOSE_BIT]),
            int(world.carried[e]),
            float(world.hunger_s[e]),
        )
        if m.just_closed:
            self.stats.closes[e] += 1
            if m.trapped is not None and self.kind == "T":
                if e in self.pending:
                    self._settle(e, censored=True)
                self.pending[e] = (m.trapped, int(self.step_index[e]))
        if m.done:
            self._finish(e, m)
            return
        out[e, 0] = move
        out[e, 1] = INTERACT_CLOSE_DOOR if close and not self.mask_close else 0

    def act(
        self, world: World, human_mask: np.ndarray, actions: np.ndarray, live: np.ndarray
    ) -> np.ndarray:
        """`actions [E, 2]` of the policy with the script's actions where it is in control.
        `live [E]` marks the matches that count (the script ignores the others)."""
        out = actions.copy()
        self.step_index += 1
        for e in list(self.pending):
            near = np.linalg.norm(world.zombies[e, self.pending[e][0]] - world.human[e], axis=-1)
            if near.min() <= self.p.recontact_m:
                self._settle(e, censored=False)
        for e, m in list(self.active.items()):
            self._advance(e, m, world, human_mask, out)
        idle = live & (self.step_index >= self.ready_at)
        idle[self.controlling()] = False
        rows, house, door = find_triggers(world, self.cfg, self.p, self.kind, np.nonzero(idle)[0])
        for e, h, d in zip(rows.tolist(), house.tolist(), door.tolist(), strict=True):
            m = Manoeuvre(
                self.kind,
                self.cfg,
                self.p,
                world.human[e],
                world.centers[e, h],
                world.doors[e, h],
                world.closed[e, h],
                d,
                inside=world.inside[e] == h,
            )
            self.active[e] = m
            self.stats.triggers[e] += 1
            self._advance(e, m, world, human_mask, out)
        return out

    def end(self, ended: np.ndarray) -> None:
        """Episodes that just ended: their manoeuvres stop where they are."""
        for e in np.nonzero(ended)[0].tolist():
            m = self.active.get(e)
            if m is not None:
                m.done = "episode_end"
                self._finish(e, m)
            if e in self.pending:
                self._settle(e, censored=True)
            self.step_index[e] = 0
            self.ready_at[e] = 0


@dataclass(frozen=True)
class Arm:
    name: str
    trigger_m: int | None = None  # None: the plain learner
    kind: str | None = None
    mask_close: bool = False
    overrides: dict[str, Any] = field(default_factory=dict)  # env config, a rules arm


def parse_variant(text: str) -> tuple[int, str]:
    text = text.strip().upper()
    if not text or text[-1] not in KINDS or not text[:-1].isdigit():
        raise ValueError(f"variant {text!r}: expected a trigger distance and P, H or T, e.g. 8P")
    return int(text[:-1]), text[-1]


def sweep_arms(variants: list[str]) -> list[Arm]:
    arms = [Arm("learner")]
    for v in variants:
        x, kind = parse_variant(v)
        arms.append(Arm(f"{x}{kind}", x, kind))
        arms.append(Arm(f"{x}{kind}_masked", x, kind, mask_close=True))
    return arms


def _sample(logits: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    """Categorical sample by the Gumbel trick from uniform numbers drawn per environment."""
    gumbel = -torch.log(-torch.log(uniform.clamp(1e-12, 1.0 - 1e-7)))
    return (logits + gumbel).argmax(-1)


@torch.no_grad()
def play_arm(
    config: dict[str, Any],
    human_actor: Any,
    zombie_actor: Any,
    arm: Arm,
    params: Params,
    episodes: int,
    seed: int,
    device: str = "cpu",
    num_threads: int | None = None,
) -> dict[str, Any]:
    """One episode per environment (the first, as `arena.matches.play_detailed`) of the
    learned human, under the arm's script, against the learned zombies. The networks run only
    on the matches still playing, and every environment has its own random numbers (drawn for
    all of them at every decision), so arms on the same seed share them."""
    for actor in (human_actor, zombie_actor):
        if actor.obs_version != OBS_VERSION:
            raise ValueError("arena.door_script needs checkpoints of the current layout")
    config = deep_merge(config, arm.overrides) if arm.overrides else config
    venv = ZaiVecEnv(config, num_envs=episodes, seed=seed, num_threads=num_threads)
    n = venv.num_zombies
    script = None
    if arm.kind is not None:
        p = Params(**{**params.__dict__, "trigger_m": float(arm.trigger_m)})
        script = DoorScript(config, episodes, arm.kind, p, arm.mask_close)
    rng = torch.Generator().manual_seed(seed)
    dev = torch.device(device)
    hh = human_actor.initial_state(episodes, dev)
    zh = zombie_actor.initial_state(episodes * n, dev).reshape(episodes, n, -1)
    obs = venv.reset()
    finished = np.zeros(episodes, dtype=bool)
    outcome = np.zeros(episodes, dtype=np.uint8)
    length = np.zeros(episodes, dtype=np.int64)
    closes = np.zeros(episodes, dtype=np.float64)
    ha = np.zeros((episodes, 2), dtype=np.int64)
    za = np.zeros((episodes, n), dtype=np.int64)
    while not finished.all():
        live = ~finished
        idx = torch.as_tensor(np.nonzero(live)[0], device=dev)
        u_h = torch.rand((episodes, MOVE + zai_sim.INTERACT_ACTIONS), generator=rng).to(dev)
        u_z = torch.rand((episodes, n, MOVE), generator=rng).to(dev)
        mask = obs.human_mask.copy()
        if arm.mask_close:
            mask[:, CLOSE_BIT] = False
        move, interact, h = human_actor.step(
            torch.as_tensor(obs.human_obs, device=dev)[idx],
            hh[idx],
            torch.as_tensor(mask, device=dev)[idx],
        )
        hh[idx] = h
        picked = torch.stack(
            [_sample(move.logits, u_h[idx, :MOVE]), _sample(interact.logits, u_h[idx, MOVE:])], 1
        )
        ha[:] = (STAY, 0)
        ha[live] = picked.cpu().numpy()
        z_obs = torch.as_tensor(obs.zombie_obs, device=dev)[idx]
        dist, h = zombie_actor.step(
            z_obs.reshape(-1, z_obs.shape[-1]), zh[idx].reshape(len(idx) * n, -1)
        )
        zh[idx] = h.reshape(len(idx), n, -1)
        za[:] = STAY
        za[live] = (
            _sample(dist.logits, u_z[idx].reshape(-1, MOVE)).reshape(len(idx), n).cpu().numpy()
        )
        actions = ha
        if script is not None:
            actions = script.act(read_world(obs.state, config, n), obs.human_mask, ha, live)
        step = venv.step(actions, za)
        done = step.terminated | step.truncated
        ended = done & ~finished
        outcome[ended] = step.outcome[ended]
        length[ended] = step.episode_length[ended]
        closes[ended] = STATS.get(step.final_stats, "door_closes")[ended]
        if script is not None:
            script.end(ended)
        finished |= ended
        obs = step.obs
    return {
        "outcome": outcome,
        "length_s": length * config["dt_s"] * config["action_repeat"],
        "door_closes": closes,
        "script": script.stats if script is not None else None,
    }


def arm_report(runs: list[dict[str, Any]], counts: list[int]) -> dict[str, Any]:
    """Rates and script numbers of one arm over its runs (one per zombie count)."""
    outcome = np.concatenate([r["outcome"] for r in runs])
    n = len(outcome)
    survived = float((outcome == OUTCOME_TRUNCATED).mean())
    lo, hi = wilson(survived, n)
    out: dict[str, Any] = {
        "episodes": n,
        "survived": survived,
        "survived_lo": lo,
        "survived_hi": hi,
        "caught": float((outcome == OUTCOME_CAUGHT).mean()),
        "starved": float((outcome == OUTCOME_STARVED).mean()),
        "mean_length_s": float(np.concatenate([r["length_s"] for r in runs]).mean()),
        "door_closes_per_episode": float(np.concatenate([r["door_closes"] for r in runs]).mean()),
        "survived_by_count": {
            str(c): float((r["outcome"] == OUTCOME_TRUNCATED).mean())
            for c, r in zip(counts, runs, strict=True)
        },
    }
    stats = [r["script"] for r in runs if r["script"] is not None]
    if not stats:
        return out
    triggers = int(sum(s.triggers.sum() for s in stats))
    with_close = int(sum(s.with_close.sum() for s in stats))
    ends: Counter = sum((s.ends for s in stats), Counter())
    events: Counter = sum((s.events for s in stats), Counter())
    durations = [d for s in stats for d in s.duration_s]
    out |= {
        "triggers_per_episode": triggers / n,
        "episodes_with_trigger": float(np.concatenate([s.triggers > 0 for s in stats]).mean()),
        "script_closes_per_episode": int(sum(s.closes.sum() for s in stats)) / n,
        "close_share": with_close / triggers if triggers else None,
        "manoeuvre_s": float(np.mean(durations)) if durations else None,
        # Shares of the triggers: how the manoeuvres ended and what happened in them.
        "ends": {k: v / triggers for k, v in sorted(ends.items())} if triggers else {},
        "events": {k: v / triggers for k, v in sorted(events.items())} if triggers else {},
    }
    trapped = [k for s in stats for k in s.trap_inside]
    recontact = [t for s in stats for t in s.recontact_s]
    if trapped:
        out |= {
            "trap_closes": len(trapped),
            "trap_zombies_inside": float(np.mean(trapped)),
            "trap_share_with_zombie": float(np.mean(np.array(trapped) >= 1)),
            # Until the nearest trapped zombie is within 4 m of the human again; closes whose
            # episode ended (or that were followed by another trap) first count their time so far.
            "trap_recontact_s": float(np.mean(recontact)) if recontact else None,
            "trap_recontact_censored": (
                sum(s.recontact_censored for s in stats) / len(recontact) if recontact else None
            ),
        }
    return out


def paired(a: list[dict[str, Any]], b: list[dict[str, Any]], code: int) -> dict[str, float]:
    """Rate of outcome `code` in `a` minus in `b` over the same seeds, with the 95% interval
    of the per-episode differences."""
    diff = np.concatenate(
        [
            (x["outcome"] == code).astype(np.float64) - (y["outcome"] == code)
            for x, y in zip(a, b, strict=True)
        ]
    )
    s = summarize({"d": diff})["d"]
    return {"value": s["mean"], "lo": s["lo"], "hi": s["hi"]}


def differences(
    runs: dict[str, list[dict[str, Any]]], pairs: list[tuple[str, str]]
) -> dict[str, Any]:
    out = {}
    for a, b in pairs:
        out[f"{a}_minus_{b}"] = {
            "survived": paired(runs[a], runs[b], OUTCOME_TRUNCATED),
            "caught": paired(runs[a], runs[b], OUTCOME_CAUGHT),
        }
    return out


def markdown(result: dict[str, Any]) -> str:
    def pct(v: float | None) -> str:
        return "-" if v is None else f"{100 * v:.1f}"

    def num(v: float | None, digits: int = 2) -> str:
        return "-" if v is None else f"{v:.{digits}f}"

    def delta(d: dict[str, float] | None) -> str:
        if d is None:
            return "-"
        return f"{100 * d['value']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]"

    lines = [
        "| arm | episodes | survived % | caught % | starved % | triggers/ep | closes/ep | "
        "close share % | vs learner (survived, pts) | vs masked control (survived, pts) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    diffs = result["differences"]
    for name, a in result["arms"].items():
        vs_plain = diffs.get(f"{name}_minus_learner", {}).get("survived")
        control = [k for k in diffs if k.startswith(f"{name}_minus_") and k.endswith("_masked")]
        vs_control = diffs[control[0]]["survived"] if control else None
        lines.append(
            f"| {name} | {a['episodes']} | {pct(a['survived'])} | {pct(a['caught'])} | "
            f"{pct(a['starved'])} | {num(a.get('triggers_per_episode'))} | "
            f"{num(a['door_closes_per_episode'])} | {pct(a.get('close_share'))} | "
            f"{delta(vs_plain)} | {delta(vs_control)} |"
        )
    traps = {k: a for k, a in result["arms"].items() if "trap_closes" in a}
    if traps:
        lines += [
            "",
            "| trap arm | closes | zombies inside at the close | closes with a zombie inside % | "
            "time to the next contact within 4 m (s) | of which cut short % |",
            "|---|---|---|---|---|---|",
        ]
        for name, a in traps.items():
            lines.append(
                f"| {name} | {a['trap_closes']} | {num(a['trap_zombies_inside'])} | "
                f"{pct(a['trap_share_with_zombie'])} | {num(a['trap_recontact_s'], 1)} | "
                f"{pct(a['trap_recontact_censored'])} |"
            )
    return "\n".join(lines)


def main() -> None:
    from zai_rl.policy import load_human_actor, load_zombie_actor
    from zai_rl.train import resolve

    defaults = Params()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--league-dir", type=Path)
    parser.add_argument("--human", type=Path, help="checkpoint instead of the latest snapshot")
    parser.add_argument("--zombie", type=Path, help="checkpoint instead of the latest snapshot")
    parser.add_argument("--env-config", help="instead of the league's stage config")
    parser.add_argument("--zombie-counts", type=int, nargs="+")
    parser.add_argument("--episodes-per-count", type=int, help="default 1024, 1366 with --confirm")
    parser.add_argument(
        "--variants",
        default=",".join(f"{x}{k}" for k in KINDS for x in TRIGGER_M),
        help="comma-separated variants of the sweep, e.g. 8P,8T (default: all nine)",
    )
    parser.add_argument("--confirm", action="store_true", help="re-run --variant on fresh seeds")
    parser.add_argument("--variant", help="the variant of --confirm, e.g. 8P")
    parser.add_argument(
        "--door-close-radius",
        type=float,
        help="with --confirm: a rules arm with this noise.door_close_radius_m",
    )
    parser.add_argument("--door-dist", type=float, default=defaults.door_dist_m)
    parser.add_argument("--margin-s", type=float, default=defaults.margin_s)
    parser.add_argument(
        "--hunger-s",
        type=float,
        default=defaults.hunger_s,
        help="hunger timer needed by the trigger when no food is carried",
    )
    parser.add_argument("--trap-wait-s", type=float, default=defaults.trap_wait_s)
    parser.add_argument("--trap-min-gap-m", type=float, default=defaults.trap_min_gap_m)
    parser.add_argument("--trap-min-zombies", type=int, default=defaults.trap_min_zombies)
    parser.add_argument("--seed", type=int, help="base seed (the zombie count is added)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=8, help="simulation threads")
    parser.add_argument("--torch-threads", type=int, help="PyTorch CPU threads")
    parser.add_argument("--out", type=Path, help="output file instead of the league directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    root = Path(os.environ.get("ZAI_CHECKPOINT_DIR", "checkpoints"))
    league_dir = args.league_dir or root / "league" / args.run_id
    pool = json.loads((league_dir / "pool.json").read_text())
    stage = pool["stage"]
    env_cfg = load_config(resolve(args.env_config or stage["env_config"]), env_overrides=False)
    counts = args.zombie_counts or list(stage["zombie_counts"])
    latest = {s: league_entries(pool, s) for s in ("human", "zombie")}
    h_path = args.human or Path(latest["human"]["path"])
    z_path = args.zombie or Path(latest["zombie"]["path"])
    ha, za = load_human_actor(h_path, args.device), load_zombie_actor(z_path, args.device)
    params = Params(
        door_dist_m=args.door_dist,
        margin_s=args.margin_s,
        hunger_s=args.hunger_s,
        trap_wait_s=args.trap_wait_s,
        trap_min_gap_m=args.trap_min_gap_m,
        trap_min_zombies=args.trap_min_zombies,
    )

    if args.confirm:
        if not args.variant:
            parser.error("--confirm needs --variant")
        x, kind = parse_variant(args.variant)
        name = f"{x}{kind}"
        arms = sweep_arms([name])
        pairs = [(name, "learner"), (name, f"{name}_masked"), (f"{name}_masked", "learner")]
        if args.door_close_radius is not None:
            rules = f"{name}_radius{args.door_close_radius:g}"
            noise = {"noise": {"door_close_radius_m": args.door_close_radius}}
            arms.append(Arm(rules, x, kind, overrides=noise))
            pairs += [(rules, "learner"), (rules, f"{name}_masked"), (rules, name)]
        episodes = args.episodes_per_count or 1366
        base_seed = CONFIRM_SEED if args.seed is None else args.seed
        out_name = "door_script_confirm.json"
    else:
        arms = sweep_arms([v for v in args.variants.split(",") if v.strip()])
        pairs = []
        for arm in arms[1:]:
            pairs.append((arm.name, "learner"))
            if not arm.mask_close:
                pairs.append((arm.name, f"{arm.name}_masked"))
        episodes = args.episodes_per_count or 1024
        base_seed = SWEEP_SEED if args.seed is None else args.seed
        out_name = "door_script.json"

    result: dict[str, Any] = {
        "run_id": args.run_id,
        "mode": "confirm" if args.confirm else "sweep",
        "stage": stage["name"],
        "env_config": args.env_config or stage["env_config"],
        "zombie_counts": counts,
        "episodes_per_count": episodes,
        "base_seed": base_seed,
        "human": str(h_path),
        "zombie": str(z_path),
        "params": {k: v for k, v in params.__dict__.items() if k != "trigger_m"},
        "targets": {"triggers_per_episode": 0.5, "close_share": 0.7},
        "arms": {},
        "wall_s": {},
    }
    runs: dict[str, list[dict[str, Any]]] = {}
    started_all = time.time()
    for i, arm in enumerate(arms):
        started = time.time()
        runs[arm.name] = []
        for n in counts:
            cfg = deep_merge(env_cfg, {"zombie_count": n})
            t0 = time.time()
            runs[arm.name].append(
                play_arm(
                    cfg, ha, za, arm, params, episodes, base_seed + n, args.device, args.num_threads
                )
            )
            log.info(
                "%s, %d zombies: %d episodes in %.0f s", arm.name, n, episodes, time.time() - t0
            )
        report = arm_report(runs[arm.name], counts)
        if arm.overrides:
            report["overrides"] = arm.overrides
        result["arms"][arm.name] = report
        result["wall_s"][arm.name] = time.time() - started
        log.info(
            "arm %d/%d %s: survived %.1f%%, triggers/ep %s, close share %s, %.0f s (all %.0f s)",
            i + 1,
            len(arms),
            arm.name,
            100 * report["survived"],
            report.get("triggers_per_episode"),
            report.get("close_share"),
            time.time() - started,
            time.time() - started_all,
        )
    result["differences"] = differences(runs, pairs)
    result["wall_s"]["total"] = time.time() - started_all
    out = args.out or league_dir / out_name
    out.write_text(json.dumps(result, indent=1))
    log.info("wrote %s", out)
    print(markdown(result))


if __name__ == "__main__":
    main()

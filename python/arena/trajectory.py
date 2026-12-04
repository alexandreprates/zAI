"""Trajectory analysis of evaluation episodes (docs/ARCHITECTURE.md 4.10.2 c).

Answers from positions over time what a person would judge by watching replays: do the zombies
approach from several directions and cut off escape routes, does the human escape through the
gap and use doors, and does an episode look degenerate. Episodes are played on fixed seeds with
the global state recorded at every decision; the metrics are plain geometry on those arrays, so
they measure positions, not intent, and are read against the scripted pair and against the
spawn layout (zombies that spawn spread out already come "from several sides").

    python -m arena.trajectory --run-id ID [--episodes 256] [--flag-replays 8]

writes `trajectory.json` into the league directory (picked up by `arena.report`) and up to
`--flag-replays` flagged episodes as replays the viewer lists under the run (`ID-flag-*`), and
`--door-replays` learned episodes in which the human closed a door (`ID-door-*`).
"""

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import zai_sim

from zai_env.config import deep_merge, load_config
from zai_env.layout import FAR_M, STATE
from zai_env.vec import OUTCOME_CAUGHT, OUTCOMES, ZaiVecEnv

log = logging.getLogger("arena.trajectory")

# A zombie this close is part of the chase (the surround shaping range). Both this and the
# escape distance shrink to a fifth of the map on small maps, where 30 m is half the world.
NEAR_M = 30.0
MAP_SHARE = 0.2
SECTORS = 8
DIRECTIONS = 16  # escape directions tested for the cut-off
ESCAPE_M = 30.0  # how far the human has to get along a direction
LEAD_S = 10.0  # "where the human is going": its position this much later
DOOR_M = 5.0  # a zombie this close to a door covers it
CLOSE_NEAR_M = 20.0  # a door closed with a zombie this close is a defensive close
CLOSE_ESCAPE_S = 30.0  # ... and worked if the human is not caught within this time
PRE_CATCH_S = 10.0  # window before a catch
WINDOW_S = 60.0  # window of the degenerate-pattern flags
CIRCLE_BOX_M = 12.0  # ... a human that walks 40 m inside a box of this size is circling
TOUCH_M = 1.5  # a zombie this close for `TOUCH_S` without a catch (contact is at 0.6 m)
TOUCH_S = 10.0
CARRIED_CAP = 5  # the state vector stores carried / 5 (crates/zai-sim/src/obs.rs)
RESPONSE_S = 10.0  # zombies are given this long to move towards a loud noise
RESPONSE_MIN_M = 15.0  # ... those already this close are not counted
FLAGS = (
    "human_static",
    "human_circling",
    "zombies_idle",
    "zombies_stacked",
    "door_toggling",
    "adjacent_no_catch",
)


@dataclass
class Trajectories:
    """First episode of each of `E` environments, `T` decisions (padded; see `alive`)."""

    human: np.ndarray  # float32 [T, E, 2], meters
    zombies: np.ndarray  # float32 [T, E, N, 2]
    alive: np.ndarray  # bool [T, E]: the row is a decision of the episode
    inside: np.ndarray  # int16 [T, E]: house the human is in, -1 outside
    door_closed: np.ndarray  # bool [T, E, H, 2]
    doors: np.ndarray  # float32 [E, H, 2, 2]: front and back door positions
    outcome: np.ndarray  # uint8 [E]
    actions: np.ndarray  # int16 [T, E, 2 + N]: movement, interact, zombie moves
    seeds: list[int]
    decision_s: float
    map_size_m: float
    speed_ratio: float  # zombie speed / human base speed
    zombie_speed_mps: float
    carried: np.ndarray | None = None  # int16 [T, E]: food packages the human carries
    pickup_radius_m: float = 100.0
    door_radius_m: float = 200.0

    @property
    def length(self) -> np.ndarray:
        return self.alive.sum(0)


def record(
    config: dict[str, Any],
    human_factory: Any,
    zombie_factory: Any,
    episodes: int,
    seed: int,
    num_threads: int | None = None,
) -> Trajectories:
    """Plays one episode per environment (as `arena.matches.play_detailed`) and keeps the
    global state of every decision."""
    venv = ZaiVecEnv(config, num_envs=episodes, seed=seed, num_threads=num_threads)
    human = human_factory(config, episodes, seed)
    zombies = zombie_factory(config, episodes, venv.num_zombies, seed + 1)
    n = venv.num_zombies
    obs = venv.reset()
    seeds = list(venv.current_seeds())
    finished = np.zeros(episodes, dtype=bool)
    outcome = np.zeros(episodes, dtype=np.uint8)
    keys = ("h", "z", "alive", "in", "door", "act", "carried")
    rows: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    doors = None
    while not finished.all():
        s = obs.state.astype(np.float32)
        hb, zb, houses = (
            STATE.block(s, "human"),
            STATE.block(s, "zombies"),
            STATE.block(s, "houses"),
        )
        f = STATE.blocks["houses"]["fields"].index
        if doors is None:
            cols = [f("front_x"), f("front_y"), f("back_x"), f("back_y")]
            doors = (houses[..., cols] * FAR_M).reshape(episodes, -1, 2, 2).copy()
        in_house = hb[:, 0, 6:]  # house_0 .. house_9 flags
        rows["h"].append(hb[:, 0, :2] * FAR_M)
        rows["z"].append(zb[:, :n, :2] * FAR_M)
        rows["alive"].append(~finished)
        rows["carried"].append(np.rint(hb[:, 0, 4] * CARRIED_CAP).astype(np.int16))
        rows["in"].append(np.where(in_house.max(1) > 0.5, in_house.argmax(1), -1).astype(np.int16))
        rows["door"].append(houses[..., [f("front_closed"), f("back_closed")]] > 0.5)
        ha, za = human.act(obs.human_obs, obs.human_mask), zombies.act(obs.zombie_obs)
        rows["act"].append(np.concatenate([ha, za], axis=1).astype(np.int16))
        step = venv.step(ha, za)
        done = step.terminated | step.truncated
        for policy in (human, zombies):
            if hasattr(policy, "reset"):
                policy.reset(done)
        ended = done & ~finished
        outcome[ended] = step.outcome[ended]
        finished |= ended
        obs = step.obs
    return Trajectories(
        human=np.stack(rows["h"]),
        zombies=np.stack(rows["z"]),
        alive=np.stack(rows["alive"]),
        inside=np.stack(rows["in"]),
        door_closed=np.stack(rows["door"]),
        doors=doors,
        outcome=outcome,
        actions=np.stack(rows["act"]),
        seeds=seeds,
        decision_s=config["dt_s"] * config["action_repeat"],
        map_size_m=config["map_size_m"],
        speed_ratio=config["zombie"]["speed_mps"] / config["human"]["base_speed_mps"],
        zombie_speed_mps=config["zombie"]["speed_mps"],
        carried=np.stack(rows["carried"]),
        pickup_radius_m=config["noise"]["food_pickup_radius_m"],
        door_radius_m=config["noise"]["door_close_radius_m"],
    )


def ring(delta: np.ndarray, near: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Widest angular gap between the bearings of the `near` zombies around the human: its
    size in degrees (360 with fewer than two zombies) and the direction of its middle in
    radians. Below 180 degrees the human is inside the zombies' polygon."""
    angle = np.where(near, np.arctan2(delta[..., 1], delta[..., 0]), np.inf)
    angle = np.sort(angle, axis=-1)
    count = near.sum(-1)
    last = np.take_along_axis(angle, np.maximum(count - 1, 0)[..., None], axis=-1)
    with np.errstate(invalid="ignore"):
        gaps = np.concatenate([np.diff(angle, axis=-1), angle[..., :1] + 2 * np.pi - last], -1)
    gaps = np.where(np.isfinite(gaps), gaps, -np.inf)
    widest = gaps.argmax(-1)[..., None]
    size = np.take_along_axis(gaps, widest, -1)[..., 0]
    # The gap after the last bearing wraps around; every other gap starts at its own bearing.
    start = np.where(widest == angle.shape[-1] - 1, last, np.take_along_axis(angle, widest, -1))
    with np.errstate(invalid="ignore"):
        middle = start[..., 0] + size / 2
    size = np.where(count >= 2, size, 2 * np.pi)
    middle = np.where(count >= 1, np.where(np.isfinite(middle), middle, 0.0), 0.0)
    return np.degrees(size), middle


def max_gap_deg(delta: np.ndarray, near: np.ndarray) -> np.ndarray:
    return ring(delta, near)[0]


def sectors_occupied(delta: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Number of the `SECTORS` sectors around the human that hold a near zombie."""
    sector = np.floor((np.arctan2(delta[..., 1], delta[..., 0]) + np.pi) / (2 * np.pi / SECTORS))
    sector = np.clip(sector, 0, SECTORS - 1)
    return sum((near & (sector == k)).any(-1) for k in range(SECTORS))


def cutoff_fraction(
    human: np.ndarray,
    zombies: np.ndarray,
    ratio: float,
    map_size_m: float,
    escape_m: float = ESCAPE_M,
    chunk: int = 4096,
) -> np.ndarray:
    """Share of `DIRECTIONS` straight escape lines that are cut: a zombie can reach some point
    of the first `escape_m` meters no later than the human (human at base speed), or the line
    leaves the map. `human` is `[B, 2]`, `zombies` `[B, N, 2]`; walls are ignored."""
    theta = np.arange(DIRECTIONS) * (2 * np.pi / DIRECTIONS)
    unit = np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)  # [K, 2]
    reach = np.arange(2.0, escape_m + 1e-6, 2.0, dtype=np.float32)  # [S]
    out = np.zeros(len(human), dtype=np.float32)
    for i in range(0, len(human), chunk):
        h, z = human[i : i + chunk], zombies[i : i + chunk]
        points = h[:, None, None, :] + reach[None, :, None, None] * unit[None, None, :, :]
        dist = np.linalg.norm(points[:, :, :, None, :] - z[:, None, None, :, :], axis=-1)
        caught = (dist <= ratio * reach[None, :, None, None]).any(axis=(1, 3))  # [B, K]
        outside = ((points < 0.0) | (points > map_size_m)).any(axis=(1, 3))
        out[i : i + chunk] = (caught | outside).mean(1)
    return out


def nanmean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-environment mean over time of `values [T, E]` where `mask`; NaN without samples."""
    total = np.where(mask, values, 0.0).sum(0)
    count = mask.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def analyze(tr: Trajectories) -> dict[str, np.ndarray]:
    """Per-episode metrics `[E]` (NaN where an episode has no sample) and boolean flags."""
    alive, dt = tr.alive, tr.decision_s
    t_max, envs = alive.shape
    length = tr.length
    delta = tr.zombies - tr.human[:, :, None, :]
    dist = np.linalg.norm(delta, axis=-1)  # [T, E, N]
    scale = min(1.0, MAP_SHARE * tr.map_size_m / NEAR_M)
    near = dist <= NEAR_M * scale
    chase = alive & near.any(-1)
    everyone = np.ones_like(near)
    gap, gap_middle = ring(delta, near)
    out: dict[str, np.ndarray] = {
        "chase_fraction": chase.sum(0) / np.maximum(length, 1),
        "chase_sectors": nanmean(sectors_occupied(delta, near).astype(np.float64), chase),
        "chase_max_gap_deg": nanmean(gap, chase),
        "encircled_fraction": nanmean((gap < 180.0).astype(np.float64), chase),
        # The spawn layout: all zombies, whatever the distance, at the first decision.
        "spawn_max_gap_deg": max_gap_deg(delta[0], everyone[0]),
    }

    # Before a catch: is the ring closing?
    caught = tr.outcome == OUTCOME_CAUGHT
    w = max(1, round(PRE_CATCH_S / dt))
    step = np.arange(t_max)[:, None]
    last = alive & (step >= length - w)
    earlier = alive & (step >= length - 3 * w) & (step < length - 2 * w)
    out["gap_pre_catch_deg"] = np.where(caught, nanmean(gap, last), np.nan)
    out["gap_closing_deg"] = np.where(caught, nanmean(gap, earlier) - nanmean(gap, last), np.nan)

    # Escape-route cut-off on the chase decisions.
    cut = np.full((t_max, envs), np.nan)
    ti, ei = np.nonzero(chase)
    if len(ti):
        cut[ti, ei] = cutoff_fraction(
            tr.human[ti, ei], tr.zombies[ti, ei], tr.speed_ratio, tr.map_size_m, ESCAPE_M * scale
        )
    out["cutoff_fraction"] = nanmean(np.nan_to_num(cut), chase)
    out["cutoff_pre_catch"] = np.where(caught, nanmean(np.nan_to_num(cut), chase & last), np.nan)

    # Velocities from consecutive decisions of the same episode.
    moving = alive[1:] & alive[:-1]
    h_vel = np.zeros_like(tr.human)
    h_vel[:-1] = np.where(moving[..., None], tr.human[1:] - tr.human[:-1], 0.0)
    z_vel = np.zeros_like(tr.zombies)
    z_vel[:-1] = np.where(moving[..., None, None], tr.zombies[1:] - tr.zombies[:-1], 0.0)

    def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where((na > 1e-6) & (nb > 1e-6), (a * b).sum(-1) / (na * nb), np.nan)

    # Zombies heading to where the human is going rather than to where it is.
    lead = max(1, round(LEAD_S / dt))
    future = np.minimum(step + lead, np.maximum(length - 1, 0))  # [T, E]
    h_future = np.take_along_axis(tr.human, future[..., None], axis=0)
    to_future = cosine(z_vel, h_future[:, :, None, :] - tr.zombies)
    to_now = cosine(z_vel, -delta)
    both = near & chase[..., None] & np.isfinite(to_future) & np.isfinite(to_now)
    diff = np.where(both, to_future - to_now, 0.0).sum(-1)
    out["lead_advantage"] = nanmean(diff / np.maximum(both.sum(-1), 1), both.any(-1))

    # The human's side: leaving through the gap of the ring, compared with plain fleeing.
    in_ring = chase & (near.sum(-1) >= 2)
    gap_dir = np.stack([np.cos(gap_middle), np.sin(gap_middle)], axis=-1)
    gap_cos = cosine(h_vel, gap_dir)
    out["gap_escape_cos"] = nanmean(np.nan_to_num(gap_cos), in_ring & np.isfinite(gap_cos))
    closest = np.repeat(dist.argmin(-1)[..., None, None], 2, axis=-1)
    nearest = np.take_along_axis(delta, closest, axis=2)[:, :, 0, :]
    flee = cosine(h_vel, -nearest)
    out["flee_nearest_cos"] = nanmean(np.nan_to_num(flee), chase & np.isfinite(flee))

    # Doors: covered by zombies while the human is inside, and closed with zombies near.
    inside = alive & (tr.inside >= 0)
    house = np.maximum(tr.inside, 0)
    own = tr.doors[np.arange(envs)[None, :], house]  # [T, E, 2, 2]
    door_dist = np.linalg.norm(tr.zombies[:, :, :, None, :] - own[:, :, None, :, :], axis=-1)
    covered = (door_dist <= DOOR_M).any(2).mean(-1)
    out["inside_fraction"] = inside.sum(0) / np.maximum(length, 1)
    out["doors_covered"] = nanmean(covered, inside)
    closes = np.zeros((t_max, envs), dtype=bool)
    closes[:-1] = moving & (tr.door_closed[1:] & ~tr.door_closed[:-1]).any(axis=(2, 3))
    defensive = closes & (dist.min(-1) <= CLOSE_NEAR_M)
    horizon = round(CLOSE_ESCAPE_S / dt)
    worked = defensive & ((length - step > horizon) | ~caught)
    out["door_closes"] = closes.sum(0).astype(np.float64)
    out["defensive_closes"] = defensive.sum(0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["defensive_close_escape"] = np.where(
            defensive.sum(0) > 0, worked.sum(0) / defensive.sum(0), np.nan
        )

    # Response to loud noises (pickups and door closes): do the zombies in earshot move to
    # the source? 1 is a straight run at full speed, 0 no approach, negative moving away.
    loud = np.zeros((t_max, envs))
    if tr.carried is not None:
        picked = np.zeros((t_max, envs), dtype=bool)
        picked[:-1] = moving & (tr.carried[1:] > tr.carried[:-1])
        loud = np.where(picked, tr.pickup_radius_m, loud)
        # Noise discipline: how far the nearest zombie is when the human picks food up.
        out["pickup_zombie_dist_m"] = nanmean(dist.min(-1), picked)
    loud = np.where(closes, tr.door_radius_m, loud)
    horizon_n = max(1, round(RESPONSE_S / dt))
    response: list[list[float]] = [[] for _ in range(envs)]
    for t, e in zip(*np.nonzero(loud > 0), strict=True):
        start, end = t + 1, min(t + 1 + horizon_n, length[e] - 1)
        if end <= start:
            continue
        source = tr.human[start, e]
        before = np.linalg.norm(tr.zombies[start, e] - source, axis=-1)
        after = np.linalg.norm(tr.zombies[end, e] - source, axis=-1)
        heard = (before > RESPONSE_MIN_M) & (before <= loud[t, e])
        if heard.any():
            reach = tr.zombie_speed_mps * (end - start) * dt
            response[e].append(float(np.clip((before - after)[heard] / reach, -1.0, 1.0).mean()))
    out["noise_events"] = np.array([len(r) for r in response], dtype=np.float64)
    out["noise_response"] = np.array([np.mean(r) if r else np.nan for r in response])

    # Degenerate patterns.
    win = max(1, round(WINDOW_S / dt))
    enough = length >= win
    h_speed = np.linalg.norm(h_vel, axis=-1)  # meters per decision
    z_speed = np.linalg.norm(z_vel, axis=-1) / dt
    cum = np.cumsum(np.where(alive, h_speed, 0.0), axis=0)
    path = np.full((t_max, envs), np.inf)
    box = np.full((t_max, envs), np.inf)
    if t_max > win:
        views = np.lib.stride_tricks.sliding_window_view(tr.human, win + 1, axis=0)
        extent = (views.max(-1) - views.min(-1)).max(-1)  # [T - win, E]
        valid = alive[win:]
        path[win:] = np.where(valid, cum[win:] - cum[:-win], np.inf)
        box[win:] = np.where(valid, extent, np.inf)
    out["human_static"] = enough & (path < 5.0).any(0)
    out["human_circling"] = enough & ((path > 40.0) & (box < CIRCLE_BOX_M) & (path < np.inf)).any(0)
    mean_speed = np.where(alive[..., None], z_speed, 0.0).sum(0) / np.maximum(length, 1)[:, None]
    slow = mean_speed < 0.2 * tr.zombie_speed_mps
    out["zombies_idle"] = enough & (slow.mean(-1) > 0.5)
    centroid = tr.zombies.mean(2, keepdims=True)
    packed = (np.linalg.norm(tr.zombies - centroid, axis=-1) <= 3.0).mean(-1) >= 0.75
    out["zombies_stacked"] = enough & (nanmean(packed.astype(np.float64), alive) > 0.5)
    out["door_toggling"] = window_sum(closes, round(30.0 / dt)).max(0) >= 6
    adjacent = alive & (dist.min(-1) <= TOUCH_M)
    out["adjacent_no_catch"] = ~caught & (adjacent.sum(0) * dt >= TOUCH_S)
    return out


def window_sum(events: np.ndarray, steps: int) -> np.ndarray:
    """Events of `[T, E]` inside the window of `steps` decisions ending at each decision."""
    cum = np.cumsum(events, axis=0)
    out = cum.copy()
    if len(events) > steps:
        out[steps:] = cum[steps:] - cum[:-steps]
    return out


def summarize(metrics: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Mean and 95% interval (normal approximation) over the episodes that have a value."""
    out = {}
    for name, values in metrics.items():
        v = np.asarray(values, dtype=np.float64)
        v = v[np.isfinite(v)]
        if not len(v):
            out[name] = {"mean": None, "lo": None, "hi": None, "n": 0}
            continue
        half = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        out[name] = {
            "mean": float(v.mean()),
            "lo": float(v.mean() - half),
            "hi": float(v.mean() + half),
            "n": len(v),
        }
    return out


def flagged(metrics: dict[str, np.ndarray]) -> list[tuple[int, list[str]]]:
    """(environment, flag names) of the episodes with at least one flag."""
    out = []
    for e in range(len(metrics[FLAGS[0]])):
        names = [f for f in FLAGS if bool(metrics[f][e])]
        if names:
            out.append((e, names))
    return out


def door_episodes(metrics: dict[str, np.ndarray]) -> list[tuple[int, int]]:
    """(environment, door closes) of the episodes in which the human closed a door."""
    closes = metrics["door_closes"]
    return [(e, int(closes[e])) for e in range(len(closes)) if closes[e] > 0]


def replay_of(tr: Trajectories, env: int, config: dict[str, Any]) -> dict[str, Any]:
    """Replay fields of one recorded episode (re-simulated for its final state hash)."""
    seed, n = tr.seeds[env], int(tr.length[env])
    sim = zai_sim.Env(json.dumps(config), seed)
    actions = []
    for row in tr.actions[:n, env]:
        movement, interact, zs = int(row[0]), int(row[1]), [int(a) for a in row[2:]]
        actions.append([movement, interact, *zs])
        sim.step(movement, interact, zs)
    return {
        "config": json.loads(sim.config_json),
        "seed": seed,
        "actions": actions,
        "outcome": OUTCOMES[sim.outcome],
        "final_hash": f"{sim.state_hash():016x}",
    }


def league_entries(pool: dict[str, Any], side: str) -> dict[str, Any]:
    """Latest league snapshot of a side from `pool.json`."""
    entries = [e for e in pool["sides"][side] if e.get("path")]
    league = [e for e in entries if e["source"] == "league"] or entries
    return max(league, key=lambda e: e["steps"])


def main() -> None:
    from arena.export_replays import replay_id_prefix, write_replay
    from zai_rl.bots import ScriptedHuman, ScriptedZombies
    from zai_rl.policy import (
        RecurrentHumanPolicy,
        RecurrentZombiePolicy,
        load_human_actor,
        load_zombie_actor,
    )
    from zai_rl.train import resolve

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--league-dir", type=Path)
    parser.add_argument("--human", type=Path, help="checkpoint instead of the latest snapshot")
    parser.add_argument("--zombie", type=Path, help="checkpoint instead of the latest snapshot")
    parser.add_argument("--env-config", help="instead of the league's stage config")
    parser.add_argument("--zombie-counts", type=int, nargs="+")
    parser.add_argument("--episodes", type=int, default=256, help="per zombie count")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--flag-replays", type=int, default=8, help="flagged episodes to export")
    parser.add_argument(
        "--door-replays", type=int, default=8, help="episodes with a door closed to export"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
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
    pairs = {
        "learned": (
            lambda c, e, s: RecurrentHumanPolicy(ha, e, args.device, config=c),
            lambda c, e, k, s: RecurrentZombiePolicy(za, e, k, args.device, config=c),
        ),
        # References of the tactic criteria (4.10.2 b): one side scripted against the same
        # learned opponent, so a difference belongs to the side that changed.
        "ref_zombie": (
            lambda c, e, s: RecurrentHumanPolicy(ha, e, args.device, config=c),
            lambda c, e, k, s: ScriptedZombies(c, e, k, seed=s),
        ),
        "ref_human": (
            lambda c, e, s: ScriptedHuman(c, e, seed=s),
            lambda c, e, k, s: RecurrentZombiePolicy(za, e, k, args.device, config=c),
        ),
        "scripted": (
            lambda c, e, s: ScriptedHuman(c, e, seed=s),
            lambda c, e, k, s: ScriptedZombies(c, e, k, seed=s),
        ),
    }
    report: dict[str, Any] = {
        "run_id": args.run_id,
        "stage": stage["name"],
        "zombie_counts": counts,
        "episodes_per_count": args.episodes,
        "human": str(h_path),
        "zombie": str(z_path),
        "pairs": {},
        "flagged": [],
        "door_episodes": [],
    }
    data = os.environ.get("ZAI_DATA_DIR")
    exported = {"flag": 0, "door": 0}

    def export(kind: str, limit: int, tr: Trajectories, env: int, cfg: dict[str, Any]) -> Any:
        """Writes one learned episode as the replay `ID-<kind>-zN-<env>`, up to `limit`."""
        if not data or exported[kind] >= limit:
            return None
        rid = f"{replay_id_prefix(args.run_id)[:40]}-{kind}-z{cfg['zombie_count']}-{env}"
        replay = {
            "id": rid,
            "match_id": args.run_id,
            "episode": 0,
            "created_at": int(time.time()),
            "human": "policy",
            "zombies": "policy",
            **replay_of(tr, env, cfg),
        }
        write_replay(Path(data) / "replays", replay)
        exported[kind] += 1
        return rid

    for name, (hf, zf) in pairs.items():
        collected: dict[str, list[np.ndarray]] = {}
        for n in counts:
            cfg = deep_merge(env_cfg, {"zombie_count": n})
            started = time.time()
            tr = record(cfg, hf, zf, args.episodes, 4242 + n, args.num_threads)
            metrics = analyze(tr)
            for key, values in metrics.items():
                collected.setdefault(key, []).append(np.asarray(values, dtype=np.float64))
            log.info(
                "%s, %d zombies: %d episodes in %.0f s",
                name,
                n,
                args.episodes,
                time.time() - started,
            )
            if name != "learned":
                continue
            for env, flags in flagged(metrics):
                rid = export("flag", args.flag_replays, tr, env, cfg)
                report["flagged"].append(
                    {"zombies": n, "seed": tr.seeds[env], "flags": flags, "replay": rid}
                )
            for env, closes in door_episodes(metrics):
                rid = export("door", args.door_replays, tr, env, cfg)
                report["door_episodes"].append(
                    {"zombies": n, "seed": tr.seeds[env], "door_closes": closes, "replay": rid}
                )
        merged = {k: np.concatenate(v) for k, v in collected.items()}
        report["pairs"][name] = summarize(merged)
    (league_dir / "trajectory.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

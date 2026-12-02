"""Evaluation-only ablations of the definition of done (docs/ARCHITECTURE.md 4.10.2).

- **H3, doors matter:** the latest human against the latest zombies, with and without the
  close-door action (masked at evaluation). Doors matter if survival drops without it.
- **Z4, coordination, not speed:** the latest zombies as a full team and as a mixed team in
  which half of the zombies act from the scripted bot, against the latest human. The team
  coordinates if the full team catches more.

    python -m arena.ablations --run-id ID [--episodes 1024]

writes `ablations.json` into the league directory (picked up by `arena.report`).
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import zai_sim

from zai_env.config import deep_merge, load_config
from zai_env.vec import OUTCOME_CAUGHT, OUTCOME_STARVED, OUTCOME_TRUNCATED

from .matches import play_detailed

log = logging.getLogger("arena.ablations")

INTERACT_CLOSE_DOOR = 2  # crates/zai-sim/src/env.rs
H3_DROP = 0.03  # survival must drop by this much without doors
Z4_GAIN = 0.05  # the full team must catch this much more than the mixed team


class NoDoors:
    """A human policy that can never close a door."""

    def __init__(self, policy: Any):
        self.policy = policy

    def act(self, human_obs: np.ndarray, human_mask: np.ndarray) -> np.ndarray:
        mask = human_mask.copy()
        mask[:, zai_sim.MOVE_ACTIONS + INTERACT_CLOSE_DOOR] = False
        return self.policy.act(human_obs, mask)

    def reset(self, ended: np.ndarray) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset(ended)


class MixedTeam:
    """A zombie team whose odd-numbered members act from `other` instead of `policy`."""

    def __init__(self, policy: Any, other: Any):
        self.policy, self.other = policy, other

    def act(self, zombie_obs: np.ndarray) -> np.ndarray:
        mine, theirs = self.policy.act(zombie_obs), self.other.act(zombie_obs)
        swap = np.arange(mine.shape[1]) % 2 == 1
        return np.where(swap[None, :], theirs, mine)

    def reset(self, ended: np.ndarray) -> None:
        for p in (self.policy, self.other):
            if hasattr(p, "reset"):
                p.reset(ended)


def difference(a: float, b: float, n_a: int, n_b: int) -> dict[str, float]:
    """`a - b` of two rates with a 95% interval (normal approximation)."""
    half = 1.96 * (a * (1 - a) / n_a + b * (1 - b) / n_b) ** 0.5
    return {"value": a - b, "lo": a - b - half, "hi": a - b + half}


def rates(outcomes: list[np.ndarray]) -> dict[str, Any]:
    o = np.concatenate(outcomes)
    return {
        "episodes": len(o),
        "survived": float((o == OUTCOME_TRUNCATED).mean()),
        "caught": float((o == OUTCOME_CAUGHT).mean()),
        "starved": float((o == OUTCOME_STARVED).mean()),
    }


def main() -> None:
    from zai_rl.bots import ScriptedZombies
    from zai_rl.policy import (
        RecurrentHumanPolicy,
        RecurrentZombiePolicy,
        load_human_actor,
        load_zombie_actor,
    )
    from zai_rl.train import resolve

    from .trajectory import league_entries

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--league-dir", type=Path)
    parser.add_argument("--env-config", help="instead of the league's stage config")
    parser.add_argument("--zombie-counts", type=int, nargs="+")
    parser.add_argument("--episodes", type=int, default=1024, help="per zombie count and arm")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(os.environ.get("ZAI_CHECKPOINT_DIR", "checkpoints"))
    league_dir = args.league_dir or root / "league" / args.run_id
    pool = json.loads((league_dir / "pool.json").read_text())
    stage = pool["stage"]
    env_cfg = load_config(resolve(args.env_config or stage["env_config"]), env_overrides=False)
    counts = args.zombie_counts or list(stage["zombie_counts"])
    latest = {s: league_entries(pool, s) for s in ("human", "zombie")}
    dev = args.device
    ha = load_human_actor(Path(latest["human"]["path"]), dev)
    za = load_zombie_actor(Path(latest["zombie"]["path"]), dev)

    def human(c, e, s):
        return RecurrentHumanPolicy(ha, e, dev, config=c)

    def zombies(c, e, k, s):
        return RecurrentZombiePolicy(za, e, k, dev, config=c)

    arms = {
        "baseline": (human, zombies),
        "no_doors": (lambda c, e, s: NoDoors(human(c, e, s)), zombies),
        "mixed_team": (
            human,
            lambda c, e, k, s: MixedTeam(zombies(c, e, k, s), ScriptedZombies(c, e, k, seed=s)),
        ),
    }
    result: dict[str, Any] = {
        "run_id": args.run_id,
        "stage": stage["name"],
        "zombie_counts": counts,
        "episodes_per_count": args.episodes,
        "human": latest["human"]["id"],
        "zombie": latest["zombie"]["id"],
        "arms": {},
    }
    for name, (hf, zf) in arms.items():
        outcomes = []
        for n in counts:
            started = time.time()
            cfg = deep_merge(env_cfg, {"zombie_count": n})
            ep = play_detailed(cfg, hf, zf, args.episodes, 4242 + n, args.num_threads)
            outcomes.append(ep.outcome)
            log.info(
                "%s, %d zombies: %d episodes in %.0f s",
                name,
                n,
                args.episodes,
                time.time() - started,
            )
        result["arms"][name] = rates(outcomes)
    base, doors, mixed = (result["arms"][k] for k in ("baseline", "no_doors", "mixed_team"))
    n = base["episodes"]
    h3 = difference(base["survived"], doors["survived"], n, n)
    z4 = difference(base["caught"], mixed["caught"], n, n)
    result["h3_doors"] = {
        **h3,
        "threshold": H3_DROP,
        "pass": h3["value"] >= H3_DROP and h3["lo"] > 0,
    }
    result["z4_team"] = {
        **z4,
        "threshold": Z4_GAIN,
        "pass": z4["value"] >= Z4_GAIN and z4["lo"] > 0,
    }
    (league_dir / "ablations.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

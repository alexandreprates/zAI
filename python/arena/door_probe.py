"""Door diagnostic of a league (criterion H3, docs/ARCHITECTURE.md 4.10.2): can a human gain
anything from closing doors against the league's zombies under the current rules?

Two human best responses are fine-tuned from the league's human against its frozen zombies on
the league's current stage, with the single-side trainer and the same settings as the
exploitability probe (`arena.probe`): one keeps the close-door action, the other has it masked
for the whole training (`mask_close_door`). Both, and the league's human with and without the
action, then play the frozen zombies on the same seeds. A best response that survives clearly
more with doors than without says the league's human has not learned to use them (a training
question); no difference says doors are worth nothing against these zombies (a rules question).

    python -m arena.door_probe --run-id ID --steps 20000000

Writes `<league dir>/door_probe.json`.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import yaml

from zai_env.config import deep_merge, load_config

from .ablations import NoDoors, difference, rates
from .matches import play_detailed
from .probe import probe_config, stage_settings
from .tactics import tactic_metrics

log = logging.getLogger("arena.door_probe")

ARMS = {"doors": False, "no_doors": True}  # arm -> close-door action masked


def play_arm(
    human: Path,
    zombies: Path,
    masked: bool,
    env_cfg: dict[str, Any],
    counts: list[int],
    episodes: int,
    device: str,
    threads: int,
) -> dict[str, Any]:
    from zai_rl.policy import (
        RecurrentHumanPolicy,
        RecurrentZombiePolicy,
        load_human_actor,
        load_zombie_actor,
    )

    ha, za = load_human_actor(human, device), load_zombie_actor(zombies, device)

    def human_factory(c, e, s):
        policy = RecurrentHumanPolicy(ha, e, device, config=c)
        return NoDoors(policy) if masked else policy

    outcomes, closes = [], []
    for n in counts:
        cfg = deep_merge(env_cfg, {"zombie_count": n})
        ep = play_detailed(
            cfg,
            human_factory,
            lambda c, e, k, s: RecurrentZombiePolicy(za, e, k, device, config=c),
            episodes,
            4242 + n,
            threads,
        )
        outcomes.append(ep.outcome)
        closes.append(
            tactic_metrics(ep.stats, ep.outcome, ep.length_s)["human/door_closes_per_episode"]
        )
    return {**rates(outcomes), "door_closes_per_episode": float(sum(closes) / len(closes))}


def main() -> None:
    from zai_rl.train import resolve

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--steps", type=int, default=20_000_000, help="per best response")
    parser.add_argument("--episodes", type=int, default=1024, help="per zombie count and arm")
    parser.add_argument("--num-threads", type=int, default=10)
    parser.add_argument("--tag", default="", help="suffix of the best responses' run ids")
    parser.add_argument("--device", help="instead of the league's device")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(os.environ.get("ZAI_CHECKPOINT_DIR", "checkpoints"))
    league_dir = root / "league" / args.run_id
    state = torch.load(league_dir / "league.pt", map_location="cpu", weights_only=False)
    league = stage_settings(state)
    env_cfg = load_config(resolve(league["env_config"]), env_overrides=False)
    counts = league["zombie_counts"]
    if args.device:
        league["device"] = args.device
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    learner = root / "human" / args.run_id / "latest.pt"
    zombies = root / "zombie" / args.run_id / "latest.pt"
    millions = state["steps"] // 1_000_000
    result: dict[str, Any] = {
        "run_id": args.run_id,
        "league_steps": state["steps"],
        "env_config": league["env_config"],
        "zombie_counts": counts,
        "steps_per_best_response": args.steps,
        "episodes_per_count": args.episodes,
        "arms": {},
    }

    def play(human: Path, masked: bool) -> dict[str, Any]:
        return play_arm(
            human, zombies, masked, env_cfg, counts, args.episodes, device, args.num_threads
        )

    for arm, masked in ARMS.items():
        result["arms"][f"learner_{arm}"] = play(learner, masked)
    for arm, masked in ARMS.items():
        probe_id = f"{args.run_id}-doorprobe-{arm}-{millions}m{args.tag}"
        cfg = probe_config(league, "human", zombies, learner, args.steps, args.num_threads)
        cfg["mask_close_door"] = masked
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(cfg, f)
        log.info("best response %s: %d steps against %s", probe_id, args.steps, zombies)
        subprocess.run(
            [sys.executable, "-m", "zai_rl.train", "--config", f.name, "--run-id", probe_id],
            check=True,
            env={**os.environ, "ZAI_DATA_DIR": ""},
        )
        result["arms"][f"best_response_{arm}"] = {
            "path": str(root / "human" / probe_id / "latest.pt"),
            **play(root / "human" / probe_id / "latest.pt", masked),
        }
    arms = result["arms"]
    n = arms["learner_doors"]["episodes"]
    for name, a, b in (
        ("learner", "learner_doors", "learner_no_doors"),
        ("best_response", "best_response_doors", "best_response_no_doors"),
        ("training_with_doors", "best_response_doors", "learner_doors"),
    ):
        result[f"survived_{name}"] = difference(arms[a]["survived"], arms[b]["survived"], n, n)
    (league_dir / "door_probe.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

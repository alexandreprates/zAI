---
library_name: pytorch
tags:
- reinforcement-learning
- multi-agent
- ppo
- mappo
- self-play
---

# zAI checkpoints

Training checkpoints for [zAI](https://github.com/alexandreprates/zAI), a
humans-vs-zombies survival game used as a multi-agent reinforcement learning
environment. Two separate recurrent policies are trained: one for the single
human (PPO) and one shared by the zombies (MAPPO with a centralized critic).

This repository mirrors the project's `checkpoints`, `runs` and `data` Docker
volumes. It is updated from the code repository with `make hf-push`
(`python/zai_hub/sync.py`), one commit per push: the commit message names the
code revision the data was pushed from, and a push never deletes files.

## Layout

`human/`, `zombie/` and `league/` mirror `/checkpoints` inside the trainer
container; `runs/` and `data/` hold the other two volumes:

| Path | Content |
|---|---|
| `human/<run_id>/` | Human policy checkpoints (`latest.pt` plus periodic `it*.pt`) |
| `zombie/<run_id>/` | Zombie policy checkpoints |
| `league/<run_id>/` | League state: `league.pt`, `pool.json`, `pool/` snapshots, and the arena reports `arena.json` / `crossplay.jsonl` |
| `prof_league.out` | cProfile dump of a league profiling run |
| `runs/<run_id>/` | TensorBoard event files (`/runs` volume) |
| `data/metrics.db` | SQLite metrics database served by `zai-server` (training curves in the viewer) |
| `data/models/` | ONNX exports of the league policies, with `.json` metadata, playable in the viewer |
| `data/replays/` | Recorded episodes (action log + final state hash) |
| `data/leagues/<run_id>/` | League pool and arena reports served by `GET /api/leagues/{id}` |

Main runs:

- `human/human-s0-gpu1`: human PPO vs scripted zombies on stage S0 (M4).
- `zombie/zombie-s0small-gpu1`: zombie MAPPO vs the scripted human on `s0_small` (M5).
- `human/human-s0small-ft1`, `human/human-s0small-z10-ft2`, `zombie/zombie-s0small-crowd-ft1`: manual fine-tunes against the other side's frozen policy.
- `*-distill`: distilled starters for the league learners (observation layout v2).
- `league-s0small-short1` .. `short9`, `league-s0small-long1` (under `human/`, `zombie/` and `league/`): short league runs on `s0_small`. short1-short7 used zombies at 0.7 m/s; from short8 on they walk 0.8 m/s, and short9 adds the spawn noise (both are the game's defaults since 2026-12-01).
- `league-m6-stage1`: first stage of the curriculum league, started from short9.
- `league-cpu-pilot1`, `prof-league*`, `zombie/_discarded`: pilots, profiling runs and discarded checkpoints, kept for completeness.

Results and the reasoning behind each run are in the code repository under
`docs/ARCHITECTURE.md` (sections 4.4 to 4.9) and `docs/reports/`.

## Usage

The checkpoints only load with the zAI code, at a commit whose observation
layout and game rules match the run. From a checkout of the code repository,
after `hf auth login`, restore the Docker volumes with:

```bash
make hf-pull
make hf-pull ARGS="--run league-s0small-short9"
make hf-pull ARGS="--revision <commit or tag>"
```

The first form restores everything, the second one run, the third an earlier
version. Existing local files are kept unless `--force` is given. Then use
`--resume`, `init_checkpoint` or the `*_checkpoint` config keys as described in
the code repository.

The `.pt` files are PyTorch pickles; only load them from a source you trust.


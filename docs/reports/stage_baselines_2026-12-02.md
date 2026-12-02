# Scripted baselines of the curriculum stages under the current rules (2026-12-02)

Scripted human against scripted zombies with the default rules of 2026-12-01 (zombies at 0.8 m/s,
spawn noise on), 512 episodes per zombie count on fixed seeds (`arena.matches.play`, CPU). These
are the references of the anchor conditions (gates of `docs/ARCHITECTURE.md` 4.8.1 / 4.10.3) and
of the strength criterion ST1 (4.10.2); S0 and S1 had not been measured since the rule changes.

| Stage | Map | Zombies | Survived | Caught | Starved | Mean length |
|---|---|---|---|---|---|---|
| `s0_small` | 75 m | 6 | 0.502 | 0.213 | 0.285 | 248 s |
| `s0_small` | 75 m | 9 | 0.441 | 0.188 | 0.371 | 234 s |
| `s0_small` | 75 m | 12 | 0.371 | 0.217 | 0.412 | 224 s |
| `s0` | 150 m | 4 | 0.766 | 0.070 | 0.164 | 273 s |
| `s0` | 150 m | 6 | 0.670 | 0.074 | 0.256 | 262 s |
| `s0` | 150 m | 8 | 0.619 | 0.100 | 0.281 | 254 s |
| `s1` | 300 m | 8 | 0.549 | 0.076 | 0.375 | 489 s |
| `s1` | 300 m | 12 | 0.510 | 0.121 | 0.369 | 465 s |
| `s1` | 300 m | 16 | 0.369 | 0.129 | 0.502 | 416 s |

Means over the three counts and the thresholds they imply:

| Stage | Survived | Caught | Human anchor needs | Zombie anchor needs |
|---|---|---|---|---|
| `s0` | 0.685 | 0.081 | survived >= 0.785 (baseline + 10 pts) | caught >= 0.244 (3x baseline) |
| `s1` | 0.476 | 0.109 | survived >= 0.60 (the gate's minimum; baseline + 10 pts is 0.576) | caught >= 0.326 (3x baseline) |

The trainer measures its own baselines at the start of each stage with fewer episodes
(`gate_episodes`), so its thresholds differ from these by a few points.

Notes: the scripted human starves in 37-50% of the S1 episodes, so its survival is a weak
reference there; on every stage the scripted zombies catch little (7-22%), as before the rule
changes.

## S1 on the 100 m default game (added 2026-12-02)

The user set the default game, and with it stage S1, to 100 x 100 m (4 houses, 50 food, 5 min)
after the tables above were measured; the 300 m rows no longer describe S1. Same method
(`configs/env/s1.yaml`, 512 episodes per zombie count, seed 777, CPU):

| Stage | Map | Zombies | Survived | Caught | Starved | Mean length |
|---|---|---|---|---|---|---|
| `s1` | 100 m | 8 | 0.586 | 0.160 | 0.254 | 256 s |
| `s1` | 100 m | 12 | 0.479 | 0.150 | 0.371 | 239 s |
| `s1` | 100 m | 16 | 0.375 | 0.211 | 0.414 | 223 s |

Mean over the counts: survived 0.480, caught 0.174. Three times the caught baseline is 0.52, so
the S1 zombie anchor stays reachable.

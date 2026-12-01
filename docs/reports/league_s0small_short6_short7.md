# league-s0small-short6 / short7 results and the zombie speed probe (2026-12-01)

Runs on the RTX 3060 (12 GB), 40.1 M env steps each, arena alongside on the CPU. Plan and go
criteria: `docs/ARCHITECTURE.md` 4.8.9; previous run: `league_s0small_short5.md`.

- `league-s0small-short6` (`configs/train/league_s0small_short6_gpu.yaml`): the proposal of the
  short5 report, zombie counts 6/9/12. 5311 s, ~8.4 k steps/s.
- `league-s0small-short7` (`configs/train/league_s0small_short7_gpu.yaml`): short6 plus the
  experimental rule `noise.spawn_noise: true` (a pickup noise at the human's spawn, heard by every
  zombie whatever the distance; `configs/env/s0_small_surround_spawn_noise.yaml`). 5223 s,
  ~8.7 k steps/s.

Both configs set `zombie.grad_chunks: 4`: with 6906 zombie agents the MAPPO update ran out of memory
on the 12 GB card, so each minibatch's gradient is accumulated over 4 pieces (same update, peak
~10 GB).

**Verdict: no-go for both.** More zombies fix the balance criteria but not the zombie learner, which
again ends below its starter against the latest humans; the spawn noise gives an early gain that
fades.

## Go criteria

| Criterion | Target | short6 | short7 |
|---|---|---|---|
| Zombie vs its target (caught vs h0003, final vs starter) | >= +5 pts | 0.276 vs 0.323 (-4.7), fail | 0.232 vs 0.263 (-3.1), fail |
| Zombie Elo, final vs starter | above, non-overlapping | 1460 [1434, 1487] vs 1492 [1465, 1519], fail | 1430 [1405, 1456] vs 1471 [1450, 1500], fail |
| Zombie anchor (caught vs scripted human) | >= 0.67 | 0.875, pass | 0.870, pass |
| Human Elo, final vs starter | not below | 1619 vs 1357, pass | 1635 vs 1350, pass |
| Balance: group A `s_z`, last 10 M | >= 0.25 | 0.262, pass | 0.222 (min 0.198), fail |
| `frozen_frac_human` | <= 0.5 | 0.26, pass | 0.22, pass |
| Zombie `approx_kl`, median last 10 M | [0.002, 0.03] | 0.0019, fail (borderline) | not evaluated |

## Cross-play (`arena.json`, 384 episodes per pair over 6/9/12, caught rate)

short6:

| Zombie | vs h0001 | vs h0002 | vs h0003 | vs h0004 | vs human-starter | vs scripted |
|---|---|---|---|---|---|---|
| zombie-starter | 0.411 | 0.286 | 0.323 | 0.310 | 0.768 | 0.857 |
| z0001 (10 M) | 0.422 | 0.266 | 0.250 | 0.247 | 0.690 | 0.846 |
| z0002 (20 M) | 0.396 | 0.247 | 0.201 | 0.193 | 0.641 | 0.799 |
| z0003 (30 M) | 0.417 | 0.279 | 0.229 | 0.203 | 0.648 | 0.906 |
| z0004 (40 M) | 0.404 | 0.359 | 0.276 | 0.260 | 0.578 | 0.875 |

Human Elo: starter 1357, h0001 1510, h0002 1592, h0003 1619, h0004 1619. Zombie Elo: starter 1492,
z0001 1459, z0002 1423, z0003 1448, z0004 1460.

short7 (spawn noise on, also for the starters and bots):

| Zombie | vs h0001 | vs h0002 | vs h0003 | vs h0004 | vs human-starter | vs scripted |
|---|---|---|---|---|---|---|
| zombie-starter | 0.307 | 0.258 | 0.263 | 0.284 | 0.779 | 0.857 |
| z0001 (10 M) | 0.398 | 0.276 | 0.260 | 0.208 | 0.745 | 0.872 |
| z0002 (20 M) | 0.453 | 0.336 | 0.247 | 0.245 | 0.708 | 0.885 |
| z0003 (30 M) | 0.344 | 0.339 | 0.203 | 0.190 | 0.589 | 0.839 |
| z0004 (40 M) | 0.336 | 0.279 | 0.232 | 0.180 | 0.565 | 0.870 |

Human Elo: starter 1350, h0001 1536, h0002 1578, h0003 1628, h0004 1635. Zombie Elo: starter 1471,
z0001 1473, z0002 1488, z0003 1434, z0004 1430.

Starvation is 1-8% in learner-vs-learner pairs in both runs.

## Reading

- Counts 6/9/12 lift the catch level (0.25-0.4 instead of ~0.2) and keep the guard mostly released,
  so the human learner improves through the whole run (Elo +260). The zombie learner shows the same
  pattern as in short3-short5: it tracks the humans of the previous 10-20 M steps (z0004 +7 pts vs
  h0002 in short6), loses against the newest one and forgets the starter human (0.77 -> 0.58 in
  both runs). Zombie entropy fell 1.92 -> 1.35 in short6.
- The spawn noise helps while the humans are still weak (z0002: +15 pts vs h0001, +8 vs h0002, Elo
  above the starter) and stops helping once the human learns to leave the announced spot; the catch
  is quicker when it happens (time to catch ~141 s vs ~160 s in short6), not more frequent. This
  matches D4: information is not the limit.
- With zombie counts and information both ruled out, the remaining candidate of 4.8.9 is the zombie
  speed decision of section 7.

## Evaluation-only probe: zombie speed and hunger interval

Existing short6 checkpoints, `s0_small_surround.yaml` with one override, 256 episodes per zombie
count on the arena seeds (`arena.matches.play_detailed`), no training. The humans were trained
against 0.7 m/s zombies and 90 s hunger and have not adapted, so the numbers are an upper bound for
the zombies. Repeated evaluations differ by ~2-3 points per cell.

Caught rate against h0004 (latest short6 human), per zombie count:

| `zombie.speed_mps` | Zombie | 3 | 6 | 9 | 12 | mean 6/9/12 |
|---|---|---|---|---|---|---|
| 0.70 | starter | 0.020 | 0.145 | 0.242 | 0.445 | 0.277 |
| 0.70 | z0004 | 0.055 | 0.121 | 0.215 | 0.371 | 0.236 |
| 0.75 | starter | 0.066 | 0.129 | 0.328 | 0.578 | 0.345 |
| 0.75 | z0004 | 0.062 | 0.172 | 0.289 | 0.453 | 0.305 |
| 0.80 | starter | 0.102 | 0.215 | 0.418 | 0.602 | 0.412 |
| 0.80 | z0004 | 0.133 | 0.293 | 0.410 | 0.547 | 0.417 |
| 0.85 | starter | 0.184 | 0.391 | 0.523 | 0.723 | 0.546 |
| 0.85 | z0004 | 0.176 | 0.410 | 0.574 | 0.738 | 0.574 |

Against the human starter the zombie starter catches 0.25 / 0.58 / 0.82 / 0.87 at 0.7 m/s,
0.45 / 0.78 / 0.91 / 0.96 at 0.8 and 0.68 / 0.92 / 0.97 / 0.97 at 0.85. Starvation stays below 1.5%
at every speed.

Hunger interval (`human.hunger_interval_s`, speed 0.7), against h0004, caught / starved:

| Interval | Zombie | 3 | 6 | 9 | 12 |
|---|---|---|---|---|---|
| 60 s | starter | 0.02 / 0.05 | 0.19 / 0.03 | 0.27 / 0.09 | 0.41 / 0.07 |
| 60 s | z0004 | 0.07 / 0.04 | 0.14 / 0.04 | 0.20 / 0.06 | 0.32 / 0.06 |
| 45 s | starter | 0.04 / 0.21 | 0.10 / 0.20 | 0.20 / 0.29 | 0.44 / 0.24 |
| 45 s | z0004 | 0.04 / 0.24 | 0.13 / 0.20 | 0.21 / 0.21 | 0.31 / 0.26 |
| 20 s | starter | 0.00 / 1.00 | 0.02 / 0.95 | 0.06 / 0.93 | 0.09 / 0.91 |
| 20 s | z0004 | 0.00 / 0.98 | 0.04 / 0.94 | 0.05 / 0.94 | 0.07 / 0.93 |

- Speed acts gradually: about +7 pts of catch rate per 0.05 m/s up to 0.8 and +14 from 0.8 to 0.85
  (mean over 6/9/12). There is no cliff below 0.85; D4's 1.0 m/s gave ~98%.
- 0.8 m/s is the speed of a human carrying one package. The learned human carries 0.4 packages on
  average, so it still outruns the zombies most of the time.
- A shorter hunger interval does not raise the catch rate: it converts survival into starvation
  (which gives the zombies no reward). At 20 s more than 90% of the episodes end in starvation with
  these humans.

## Proposal (not approved): `league-s0small-short8`, the zombie speed decision

short6 with `zombie.speed_mps: 0.8` (env config `s0_small_surround.yaml` plus that override), counts
6/9/12, spawn noise off, everything else unchanged. Before adaptation the catch rate against the
latest human is ~0.41, which leaves room for the human learner to answer while staying above the
0.25 balance floor; 0.85 (~0.56) is the fallback if `s_z` falls back to ~0.25. This is a PRD rule
change (`ZAI_PRD.md`, `docs/ARCHITECTURE.md` section 7) and needs the user's approval; the starters
were distilled at 0.7 m/s and are reused as they are. Go criteria as for short6.

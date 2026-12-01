# league-s0small-short9 results (2026-12-01)

Run: `league-s0small-short9`, 40.1 M env steps on the RTX 3060 in 5193 s (~7.7 k steps/s over all
iterations, ~8.3 k with both sides updating). Config `configs/train/league_s0small_short9_gpu.yaml`
= short8 (counts 6/9/12, zombies at 0.8 m/s, by then the default speed) with the spawn noise on
(`noise.spawn_noise`, `configs/env/s0_small_surround_spawn_noise.yaml`), requested by the user.
Arena alongside on the CPU with the same env config. Plan and go criteria:
`docs/ARCHITECTURE.md` 4.8.9; baseline: `league_s0small_short8.md`.

`league-s0small-long1` (short8's config for 100 M steps) was started before this run and stopped by
the user's request at 29.9 M steps to free the GPU; at 20 M its zombie snapshots were level with the
starter in Elo (1431 vs 1433) and +4 pts against h0002. It can be resumed from its `league.pt`.

**Verdict: go**, and better than short8 on every zombie criterion.

## Go criteria

| Criterion | Target | short9 | short8 |
|---|---|---|---|
| Zombie vs its target (caught vs h0003, final vs starter) | >= +5 pts | 0.604 vs 0.422 (+18.2), pass | +14.0 |
| Zombie Elo, final vs starter | above, non-overlapping | 1554 [1529, 1583] vs 1409 [1384, 1435], pass | 1455 vs 1375 |
| Zombie anchor (caught vs scripted human) | >= 0.67 | 0.919, pass | 0.891 |
| Human Elo, final vs starter | not below | h0004 1496 vs 1146, pass | 1439 vs 1150 |
| Balance: group A `s_z`, last 10 M | >= 0.25, no window < 0.1 after 10 M | 0.532, min 0.497, pass | 0.416 |
| `frozen_frac_human` | <= 0.5 | 0.00, pass | 0.00 |
| Zombie `approx_kl`, median last 10 M | [0.002, 0.03] | 0.0017, fail (borderline) | 0.0017 |

## Cross-play (`arena.json`, 384 episodes per pair over 6/9/12, caught rate)

| Zombie | vs h0001 | vs h0002 | vs h0003 | vs h0004 | vs human-starter | vs scripted |
|---|---|---|---|---|---|---|
| zombie-starter | 0.427 | 0.354 | 0.422 | 0.326 | 0.898 | 0.880 |
| z0001 (10 M) | 0.586 | 0.443 | 0.388 | 0.380 | 0.893 | 0.904 |
| z0002 (20 M) | 0.630 | 0.516 | 0.438 | 0.422 | 0.867 | 0.917 |
| z0003 (30 M) | 0.690 | 0.542 | 0.456 | 0.372 | 0.865 | 0.909 |
| z0004 (40 M) | 0.768 | 0.638 | 0.604 | 0.492 | 0.914 | 0.919 |

Human Elo: starter 1146, h0001 1360, h0002 1436, h0003 1461, h0004 1496. Zombie Elo: starter 1409,
z0001 1449, z0002 1473, z0003 1478, z0004 1554. Starvation 3-10% in learner-vs-learner pairs.

## Training dynamics

- Guard: the zombie learner was frozen for 6.5% of the iterations, all early (`s_z` 0.65-0.74
  against the unadapted human); the human learner was never frozen.
- `league/s_z`: 0.65 at 5 M, 0.61 at 10 M, 0.52-0.58 from 15 M on.
- Zombie entropy 1.73 -> 1.43, `approx_kl` flat at ~0.0017.
- Tactics (latest pair vs the starters' baseline): time to catch 123 -> 136 s, quiet dispersion
  27 -> 33 m, encircled fraction 0.15 -> 0.14; the human carries less (mean carried 1.19 -> 0.27).

## Reading

- With 0.8 m/s the spawn noise helps through the whole run. In short7 (0.7 m/s) the same rule gave
  an early gain that was gone by 30 M; here every zombie snapshot is above the previous one in Elo
  and z0004 gains +34 / +28 / +18 / +17 pts against h0001-h0004, including the newest human
  (short8: +4 against h0004).
- No forgetting: against the human starter and the scripted human z0004 is at or above the zombie
  starter (0.914 vs 0.898, 0.919 vs 0.880).
- Both sides improve: the human learner gains 350 Elo and its last snapshot is its best (in short8
  h0004 was not above h0003). The balance sits more on the zombies' side than in short8 (`s_z`
  ~0.53 vs ~0.42) but away from the guard's 0.65 release bound after the first 10 M.
- As in short8, most of the zombie gain appears between 30 M and 40 M, so a 40 M run does not show
  where the two sides settle.

## Next steps (for the user to decide)

1. Whether `noise.spawn_noise` becomes a rule of the game (`ZAI_PRD.md`, default `true`). Replays
   and configs recorded before the field existed keep working; servers built before it skip
   replays that contain it.
2. A longer league with both rules (0.8 m/s and the spawn noise), on `s0_small` or as the
   curriculum of `league_m6_gpu.yaml`, to see where the balance settles; `s_z` near 0.5 may need
   the 3/6/9 counts back on `s0_small`.

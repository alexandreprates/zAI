# league-s0small-short8 results (2026-12-01)

Run: `league-s0small-short8`, 40.1 M env steps on the RTX 3060 in 5162 s (~7.8 k steps/s over all
iterations, ~8.4 k with both sides updating). Config `configs/train/league_s0small_short8_gpu.yaml`
= short6 (counts 6/9/12) with `zombie.speed_mps: 0.8`
(`configs/env/s0_small_surround_speed08.yaml`), approved by the user after the speed probe of
`league_s0small_short6_short7.md`. Arena alongside on the CPU with the same env config. Plan and go
criteria: `docs/ARCHITECTURE.md` 4.8.9.

**Verdict: go.** First short league in which the zombie learner ends clearly above its starter
against the learned humans while the human learner keeps improving and is never frozen.

## Go criteria

| Criterion | Target | Result | |
|---|---|---|---|
| Zombie vs its target (caught vs h0003, final vs starter) | >= +5 pts | z0004 0.510 vs starter 0.370 (+14.0) | pass |
| Zombie Elo, final vs starter | above, non-overlapping | z0004 1455 [1432, 1484] vs 1375 [1355, 1403] | pass |
| Zombie anchor (caught vs scripted human) | >= 0.67 | 0.891 (trainer `anchor/caught` min 0.85) | pass |
| Human Elo, final vs starter | not below | h0004 1439 vs 1150 | pass |
| Balance: group A `s_z`, last 10 M | >= 0.25, no window < 0.1 after 10 M | 0.416, min 0.353 | pass |
| `frozen_frac_human` | <= 0.5 | 0.00 | pass |
| Zombie `approx_kl`, median last 10 M | [0.002, 0.03] | 0.0017 | fail (borderline) |

## Cross-play (`arena.json`, 384 episodes per pair over 6/9/12, caught rate)

| Zombie | vs h0001 | vs h0002 | vs h0003 | vs h0004 | vs human-starter | vs scripted |
|---|---|---|---|---|---|---|
| zombie-starter | 0.354 | 0.375 | 0.370 | 0.388 | 0.906 | 0.885 |
| z0001 (10 M) | 0.544 | 0.354 | 0.320 | 0.391 | 0.854 | 0.846 |
| z0002 (20 M) | 0.695 | 0.409 | 0.333 | 0.344 | 0.815 | 0.820 |
| z0003 (30 M) | 0.667 | 0.430 | 0.344 | 0.346 | 0.810 | 0.852 |
| z0004 (40 M) | 0.685 | 0.539 | 0.510 | 0.424 | 0.836 | 0.891 |

Human Elo: starter 1150, h0001 1325, h0002 1418, h0003 1457, h0004 1439. Zombie Elo: starter 1375,
z0001 1381, z0002 1393, z0003 1396, z0004 1455. Starvation 2-9% in learner-vs-learner pairs.

## Training dynamics

- Guard: the zombie learner was frozen for 6.5% of the iterations, all in the first ~5 M steps
  (`s_z` 0.6-0.7 against the unadapted starter human); the human learner was never frozen.
- `league/s_z`: ~0.6 until 13 M, 0.49 at 20 M, 0.35-0.42 from 26 M on.
- Zombie entropy 1.91 -> 1.48, `approx_kl` flat at ~0.0017. Human `approx_kl` falls to ~0.001 over
  the last 10 M, and h0004 is not above h0003 (Elo 1439 vs 1457, overlapping).
- Tactics (latest pair vs the starters' baseline): time to catch 111 -> 146 s, encircled fraction
  0.14 -> 0.23, quiet dispersion 28 -> 39 m; the human carries less (mean carried 1.24 -> 0.30).

## Reading

- At 0.8 m/s the zombie learner gains against every league human (+33 / +16 / +14 / +4 pts vs
  h0001-h0004) and keeps most of its level against the human starter (0.91 -> 0.84) and the
  scripted human, unlike short3-short7. Most of the gain appears between 30 M and 40 M.
- The gain against the newest human (h0004, +3.6 pts) is within noise, and the human's last
  snapshot did not improve, so 40 M steps do not show where the two sides settle. The 0.8 m/s
  level did not push the balance to the zombies' side: `s_z` ends at ~0.42 with the human still
  surviving ~60% of the group A episodes.
- Zombie `approx_kl` stays just below the 0.002 band, as in short6; with the other criteria met it
  is not treated as blocking.

## Next steps (as proposed; the user approved 1 and 2 on 2026-12-01, run `league-s0small-long1`)

1. Make 0.8 m/s the zombie speed of the game: `ZAI_PRD.md`, the default in `configs/env/default.yaml`
   and `Config`, `docs/ARCHITECTURE.md` section 7, and the stage configs. The starters and seeds
   were distilled at 0.7 m/s; they worked as starting points here.
2. A longer `s0_small` league at 0.8 m/s (or the curriculum of `league_m6_gpu.yaml`) to see whether
   the zombie gain holds once the human has had more time to answer.
3. Whether counts 6/9/12 stay, or 3/6/9 is tried again at 0.8 m/s (the probe gave 0.13 / 0.29 /
   0.41 caught at 3 / 6 / 9 before adaptation).

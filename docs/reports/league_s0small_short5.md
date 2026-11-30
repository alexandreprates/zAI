# league-s0small-short5 results (2026-11-30)

Run: `league-s0small-short5`, 40 M env steps on the P100 in 4344 s
(`configs/train/league_s0small_short5_gpu.yaml` = short4 with the zombie update of the D3 probe,
lr 1e-4 and 8 minibatches, `ent_end` 0.003, and a guard with `guard_low` 0.25 and release
[0.28, 0.65]). Arena alongside. Plan and go criteria: `docs/ARCHITECTURE.md` 4.8.9; previous run:
`league_s0small_short4.md`.

**Verdict: no-go**, worse than short4. The zombie learner ends below its starter against the latest
human, and the human learner, which this time kept improving for longer, pulled `s_z` down to ~0.2.

## Go criteria

| Criterion | Target | Result | |
|---|---|---|---|
| Zombie vs its target (caught vs h0003, final vs starter) | >= +5 pts | z0004 0.193 vs starter 0.240 (-4.7) | fail |
| Zombie Elo, final vs starter | above, non-overlapping | z0004 1334 [1309, 1360] vs 1387 [1359, 1412] | fail |
| Zombie anchor (caught vs scripted human) | >= 0.67 | 0.664 (trainer `anchor/caught` min 0.60 at ~24 M, 0.70 at the end) | fail (borderline) |
| Human Elo, final vs starter | not below | h0003 1578 vs 1414 | pass |
| Balance: group A `s_z`, last 10 M | >= 0.25, no window < 0.1 after 10 M | 0.199, min 0.157 | fail |
| `frozen_frac_human` | <= 0.5 | 0.64 | fail |
| Zombie `approx_kl`, median last 10 M | [0.002, 0.03] | 0.0014 | fail |
| Throughput, both sides updating | >= 9.8 k steps/s | 10.6 k (11.2 k over all iterations) | pass |

## Cross-play (`crossplay.jsonl`, 384 episodes per pair, caught rate)

| Zombie | vs h0001 | vs h0002 | vs h0003 (3/6/9) | vs human-starter | vs scripted | vs human-m4 |
|---|---|---|---|---|---|---|
| zombie-starter | 0.190 | 0.206 | 0.240 (0.07/0.20/0.45) | 0.570 | 0.755 | 0.940 |
| z0001 (10 M) | 0.219 | 0.190 | 0.227 | 0.510 | 0.742 | 0.901 |
| z0002 (20 M) | 0.260 | 0.284 | 0.188 | 0.401 | 0.656 | 0.870 |
| z0003 (30 M) | 0.224 | 0.253 | 0.167 | 0.362 | 0.607 | 0.885 |
| z0004 (40 M) | 0.292 | 0.268 | 0.193 (0.09/0.16/0.32) | 0.354 | 0.664 | 0.878 |

Human Elo: starter 1414, h0001 1540, h0002 1542, h0003 1578. Zombie Elo: starter 1387, z0001 1364,
z0002 1339, z0003 1307, z0004 1334. Starvation 1-2% in learner-vs-learner pairs.

The zombie snapshots gain 7-10 pts against the older humans h0001 / h0002 and lose 5 pts against
h0003, 22 pts against the human starter and 9 against the scripted human: they track the humans of
the previous 10-20 M steps and forget the rest.

## Training dynamics (per 4 M steps)

- `league/frozen_human`: 0, 0, 0.37, 1, 1, 0.26, 0.77, 1, 1, 1, 1. The new release threshold worked
  once (the human resumed at ~20 M and produced h0003), then `s_z` fell to 0.16-0.21 and the guard
  froze the human again until the end; the release (0.28) was not reached a second time.
- `league/s_z`: 0.50, 0.32, 0.22, 0.24, 0.26, 0.26, 0.16, 0.18, 0.20, 0.21.
- Zombie entropy: 1.92, 1.99, 2.00, 2.05, 2.12, 2.19, 2.28, 2.27, 2.25, 2.21, 2.23 (rising; short4:
  falling 1.84 -> 0.93). Zombie `approx_kl` flat at 0.0012-0.0015.
- Zombie learner's opponents (`pool.json`, games / zombie score): human-scripted 0, human-starter
  9788 / 0.40, human-m4 1939 / 0.90, h0001 6844 / 0.29, h0002 1938 / 0.28, h0003 1204 / 0.19.
- Tactics (group A): quiet dispersion 33.6 -> 37.7 m, time to catch 138 -> 162 s, encircled
  fraction 0.05 -> 0.13 (more encirclement, fewer catches).

## Reading

- The guard change is an improvement in kind (the human learner does resume) but at 3/6/9 zombies the
  human out-learns the zombies as soon as it updates, so `s_z` drops and the guard freezes it again.
- The gentler zombie update overshot: with lr 1e-4 the entropy bonus (0.005 -> 0.003) outweighs the
  catch signal, entropy rises and `approx_kl` stays at 0.0014. Short4's lr 3e-4 with 16 minibatches
  collapsed the entropy without a gain, short5's lr 1e-4 inflated it without a gain. Between short3,
  short4 and short5 the zombie optimizer setting has now been varied in both directions with the same
  outcome against learned humans, while the D3 probe (fixed human, 100% of envs) gained +7 pts.
- Together with D4 (zombies at 1.0 m/s catch ~98%, near-oracle hearing changes nothing) and the
  per-count rates (~0.1 / ~0.2 / ~0.4 at 3 / 6 / 9 against every learned human, all runs), the
  evidence now points at H4: at 3-9 zombies on `s0_small` the catch rate against an improving human
  is bounded by geometry and speed, and league tuning of the zombie optimizer is not the lever. This
  is the no-go branch of 4.8.9 ("further league tuning is not the lever").

## Proposal (not approved): `league-s0small-short6`, the H4 path

Config `configs/train/league_s0small_short6_gpu.yaml` = short3 plus:

1. **Zombie counts 3/6/9 -> 6/9/12** on `s0_small`. The crowd fine-tune (4.7) improved learned zombies
   against a learned human at 8-10 zombies (18% -> 49%), and 9 zombies already reach ~0.3-0.45 here.
   This is a balance decision (counts of the curriculum's first stage) and needs the user's approval.
   Cost: ~1.5x zombie agents (about 6.9 k instead of 4.6 k), so ~1.5x zombie update time; GPU memory
   was 7.0 GB at 3/6/9, so it should fit the P100's 16 GB.
2. Kept from short4/short5: change 1 (no scripted human for the zombie learner) and short5's guard
   (low 0.25, release [0.28, 0.65]).
3. Zombie update back to short3's (lr 3e-4, floor 0.5, 8 minibatches, `ent_end` 0.001), so that
   counts and guard are the only differences from the short3/short4 baseline.

Go criteria as for short4, except throughput (expected ~7-8 k steps/s with 1.5x zombies; report it,
no threshold). Command (GPU server, with `make arena-gpu ARGS="--run-id league-s0small-short6"`
alongside):

    make train-league-gpu ARGS="--config /app/configs/train/league_s0small_short6_gpu.yaml \
      --run-id league-s0small-short6 --total-steps 40000000"

If short6 is also flat, the remaining candidates from 4.8.9 are the zombie speed decision of section 7
(D4: 1.0 m/s catches ~98%, so an intermediate value such as 0.8-0.85 m/s would need a balance sweep)
and, last, the learned zombie message of 4.1 (D4 suggests it would not help).

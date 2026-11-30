# league-s0small-short4 results (2026-11-30)

Run: `league-s0small-short4`, 40 M env steps on the P100 (`configs/train/league_s0small_short4_gpu.yaml`
= short3 plus change 1, no scripted human in the zombie learner's training mix, and change 3,
zombie minibatches 8 -> 16; shaping on). Arena (`make arena-gpu`) and `make showcase` ran next to it.
Plan, hypotheses H1-H6 and go criteria: `docs/ARCHITECTURE.md` 4.8.9; short3 diagnostics:
`zombie_diagnostics_short3.md`.

**Verdict: no-go.** The zombie learner again ends no better than its starter against the learned
humans, and the guard froze the human learner from ~12 M steps to the end.

## Go criteria

| Criterion | Target | Result | |
|---|---|---|---|
| Zombie vs its target (caught vs h0002, final vs starter) | >= +5 pts | z0004 0.245 vs starter 0.224 (+2.1); peak z0003 0.302 (+7.8) | fail |
| Zombie Elo, final vs starter | above, non-overlapping | z0004 1425 [1400, 1456] vs 1455 [1432, 1478] | fail |
| Zombie anchor (caught vs scripted human) | >= 0.67 | 0.771 (trainer `anchor/caught` 0.82) | pass |
| Human Elo, final vs starter | not below | h0002 1616 vs 1483 | pass |
| Balance: group A `s_z`, last 10 M | >= 0.25, no window < 0.1 after 10 M | 0.316, min 0.24 | pass |
| `frozen_frac_human` | <= 0.5 | 0.74 (frozen from ~12 M to 40 M) | fail |
| Zombie `approx_kl`, median last 10 M | [0.002, 0.03] | 0.0025 | pass |
| Throughput, both sides updating | >= 9.8 k steps/s | 10.0 k (10.4 k over all iterations) | pass |

## Cross-play (`crossplay.jsonl`, 384 episodes per pair, caught rate; per count 3/6/9)

| Zombie | vs h0001 | vs h0002 | vs human-starter | vs scripted | vs human-m4 |
|---|---|---|---|---|---|
| zombie-starter | 0.263 | 0.224 (0.08/0.22/0.38) | 0.568 | 0.742 | 0.914 |
| z0001 (10 M) | 0.221 | 0.232 | 0.458 | 0.734 | 0.924 |
| z0002 (20 M) | 0.255 | 0.271 | 0.440 | 0.776 | 0.898 |
| z0003 (30 M) | 0.279 | 0.302 (0.12/0.34/0.45) | 0.440 | 0.810 | 0.940 |
| z0004 (40 M) | 0.229 | 0.245 (0.09/0.22/0.43) | 0.440 | 0.771 | 0.911 |

Starvation stays at 1-4% in learner-vs-learner pairs. The z0003 peak is ~1.6 Wilson half-widths
above z0004 and was not kept: the curve against the learned humans rises to 30 M and falls back,
while the score against the human starter drops from 0.57 to 0.44 and stays there.

## Training dynamics (per 4 M steps; zombie entropy corrected on 2026-11-30, an earlier version
mixed the human's and the zombie's entropy)

- `league/frozen_human`: 0, 0, 0.37, then 1.0 to the end. `s_z` was 0.25-0.33 after 10 M, below the
  release threshold 0.35, so the freeze never released; the human snapshots h0001 / h0002 are the
  same policy up to ~2 M steps of updates, and group A was a fixed target for ~28 M steps.
- Zombie entropy: 1.84, 1.77, 1.71, 1.64, 1.55, 1.44, 1.34, 1.25, 1.12, 1.00, 0.93 (falling steadily
  over the whole run while the catch rate against the frozen human did not rise).
- Zombie learner's opponents (`pool.json`, games / zombie score): human-scripted 0 (change 1 works),
  human-starter 10302 / 0.47, human-m4 1607 / 0.88, h0001 6771 / 0.31, h0002 3217 / 0.31.
- Tactics (group A): quiet dispersion ~33-34 m throughout (no clumping, H2 stays rejected), time to
  catch 135 -> 159 s, encircled fraction 0.05 -> 0.08.

## Reading

- Change 1 did what it was meant to: no scripted-human games, the weak-opponent share fell from
  ~26% to ~7% of the zombie learner's games, and the anchor still rose (0.74 -> 0.77-0.82).
- It did not make the zombie learner improve. With the human frozen this run was, for ~28 M steps,
  close to the D3 probe setup (fixed human target), yet the probe gained +6.8 pts in 10 M and the
  league zombie gained +2.1 in 40 M. Differences between the two: the probe uses lr 1e-4 and
  100% of its envs against the target; the league zombie uses lr 3e-4 (floor 1.5e-4) with 16
  minibatches and spends its C episodes on the human starter (score 0.47, the largest PFSP
  weight among the non-snapshot entries), and its entropy fell steadily from 1.84 to 0.93 while its target score peaked at 30 M and fell back. The rise-then-fall with collapsing
  entropy points at the update being too aggressive for the noisy catch signal (H5 in the other
  direction: not too small, too large after change 3), rather than at the opponent mix.
- The guard with `guard_mode: freeze` and release 0.35 can stall the human for the whole run when
  `s_z` settles in 0.25-0.35, so the league does not co-evolve.
- Per count, the zombies catch ~0.1 / ~0.25 / ~0.4 at 3 / 6 / 9 against h0002 for every snapshot,
  consistent with the speed-bound ceiling found by D4 (H4).

## Proposal: `league-s0small-short5` (approved and run on 2026-11-30)

Config `configs/train/league_s0small_short5_gpu.yaml` = short4 with:

1. **Gentler zombie update:** lr 3e-4 -> 1e-4 (the D3 probe's), minibatches 16 -> 8, `ent_end`
   0.001 -> 0.003. Tests "too aggressive" against short4's rise-then-fall. The `approx_kl`
   criterion's lower bound (0.002) may fail at this lr; read it together with the target score.
2. **Guard that releases:** `guard_low` 0.3 -> 0.25, `guard_release` [0.35, 0.65] -> [0.28, 0.65],
   still `freeze`. With short4's `s_z` (0.25-0.33) the human would have resumed updating, so the
   league co-evolves; the go criterion `frozen_frac_human <= 0.5` stays.

Unchanged: change 1 (no scripted human for the zombie learner), shaping, counts 3/6/9, shares,
PFSP. Go criteria as for short4. Command (GPU server, with `make arena-gpu ARGS="--run-id
league-s0small-short5"` and optionally `make showcase` next to it):

    make train-league-gpu ARGS="--config /app/configs/train/league_s0small_short5_gpu.yaml \
      --run-id league-s0small-short5 --total-steps 40000000"

(The make target already passes `league_s0small_gpu.yaml` first.) Launched on 2026-11-30 at 12:26 after
the user's approval; results in `league_s0small_short5.md`.

Alternative if short5 is also flat: the H4 path of 4.8.9 (counts 6/9/12 on `s0_small`, or a balance
decision on zombie speed, per D4), both user decisions.

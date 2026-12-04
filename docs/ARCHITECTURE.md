# ZAI Architecture

- **Status:** Proposed
- **Date:** 2026-11-24
- **Source of truth:** `ZAI_PRD.md` (summarized in `CLAUDE.md`)
- **Resolved by the user before this proposal:** human vision radius is 100 m; the food speed penalty is linear on base speed (`speed = 1.0 * max(0, 1 - 0.2 * carried)`, so 5+ packages means zero speed).
- **User decisions on the open questions (2026-11-24):**
  - Q1: accepted. Training runs the Rust core in-process; the server's gRPC agent API is used for evaluation and live matches.
  - Q2: option (b). Zombies perceive noise, touch, the static map layout, 10 m proximity rays and up to 8 peers within 50 m. No learned communication (kept only as an ablation).
  - Q3: food respawns by default (see section 3.2).
  - Q4: zombie count and food count defaults may be tuned by the M2 balance sweep. Speeds and noise radii stay as in the PRD.
  - Q5: pilot runs locally (macOS, CPU-only containers); full training later moves to a Linux server with an NVIDIA Tesla P100 (see section 6).
  - Q6: surviving to the 20 min cap counts as a human win in evaluation.
  - P100 server: 24 CPU cores, 64 GB RAM.
  - Definition of done and operating rules (2026-12-02): section 4.10. The verdict map is stage S1 (300 m), not the 500 m PRD map.
  - Q7 (after the M2 balance sweep): zombie speed raised from 0.5 to 0.7 m/s in the PRD; then human vision narrowed to a 120-degree frontal field of view, with defaults of 20 zombies and 120 food (scripted bots: ~12% caught, ~48% starved, ~39% survived).

---

## 1. Summary

A single deterministic simulation core written in **Rust** (`zai-sim`) is the only implementation of the game rules. It is used in two ways:

1. **Training (throughput path):** compiled into a Python extension (PyO3 + maturin) that exposes a *batched vector environment*: one `step()` call advances 1024+ environments in parallel on all CPU cores (rayon), writing observations into preallocated NumPy buffers with zero copies. A single **trainer** container (PyTorch, CUDA) hosts two independent learners: the **human learner** (recurrent PPO) and the **zombie learner** (recurrent MAPPO with parameter sharing and a centralized critic). No network hop exists in the training loop.
2. **Observation / evaluation (PRD path):** the **game server** (Rust, axum + tonic) embeds the same core, runs live matches, exposes a **gRPC agent API** through which policy processes receive observations and send actions (satisfying "models communicate with the game server"), streams state to the **web viewer** over WebSocket, and stores/serves training metrics. An **arena** container loads checkpoints, plays them against each other through the server and in-process, and computes Elo and tactic metrics.

Because both paths call the same Rust functions for physics *and* observation encoding, a policy trained in-process behaves identically when it drives a live match over gRPC.

```mermaid
flowchart LR
  subgraph TR["trainer container (GPU)"]
    VE["zai_sim.VecEnv<br/>Rust core via PyO3<br/>E=1024 envs, rayon"]
    HL["Human learner<br/>PPO + GRU"]
    ZL["Zombie learner<br/>MAPPO, shared params"]
    POOL[("snapshot pool<br/>/checkpoints")]
    VE <--> HL
    VE <--> ZL
    HL --> POOL
    ZL --> POOL
  end

  subgraph SV["server container"]
    CORE["zai-sim core<br/>live matches"]
    GRPC["gRPC agent API"]
    WS["WebSocket viewer stream"]
    MET["metrics API + SQLite"]
    WEB["static web app"]
    CORE --- GRPC
    CORE --- WS
  end

  subgraph AR["arena container"]
    EVAL["evaluator / Elo /<br/>tactic metrics"]
    PCL["policy clients<br/>(human, zombies)"]
  end

  POOL --> EVAL
  POOL --> PCL
  PCL <-->|"bidi stream"| GRPC
  HL -->|"POST /api/metrics"| MET
  ZL -->|"POST /api/metrics"| MET
  EVAL -->|"POST /api/metrics"| MET
  BR["Browser:<br/>top-down, 3D, charts"] <--> WS
  BR --> MET
  BR --> WEB
```

---

## 2. Components and responsibilities

| Component | Language / libs | Responsibility |
|---|---|---|
| `zai-sim` (crate) | Rust, `glam` (vectors), `rand_chacha` (seeded RNG) | Pure game logic, no I/O: map generation, movement, collisions, doors, food, hunger, noise routing, line-of-sight, observation/state encoding, rewards, termination. Deterministic given `(config, seed, actions)`. |
| `zai-py` (crate) | Rust, `pyo3`, `numpy` (rust-numpy), `rayon`, built with `maturin` | Python module `zai_sim`: `VecEnv` (batched, GIL released, parallel over envs, zero-copy buffers) and `Env` (single env, for tests/debug). |
| `zai-server` (crate) | Rust, `tokio`, `axum` (HTTP/WebSocket), `tonic` (gRPC), `rusqlite`, `rmp-serde` (MessagePack) | Match manager (create/run/pause, real-time with speed multiplier or lockstep), gRPC agent API, viewer WebSocket stream, replay recording, metrics ingest/query, serves the built web app. |
| `zai_env` (Python pkg) | `gymnasium`, `pettingzoo` | Thin wrappers: PettingZoo `ParallelEnv` over `zai_sim.Env` (API compliance tests, debugging, third-party libs) and a typed wrapper over `VecEnv` used by the trainer. Config loading (YAML merge; validation is delegated to Rust) and named access to observation fields using the layout exported by Rust (`zai_sim.obs_layout()`). |
| `zai_rl` (Python pkg) | `torch` 2.x | Models, recurrent PPO / MAPPO, rollout storage, co-training scheduler, snapshot pool, curriculum, scripted bots, metrics logging (TensorBoard + server push). CleanRL-style single-file-per-algorithm code, no framework. |
| `zai_agent` (Python pkg) | `grpcio`, `torch` (CPU ok) | Remote policy client: connects to the server, loads a checkpoint, batches all agents of its team per decision tick. |
| `arena` (Python entrypoint) | `zai_rl`, `zai_agent` | Cross-play evaluation, Elo, tactic metrics, showcase matches on the server for the viewer. |
| `web` | TypeScript, Vite, PixiJS (top-down), Three.js (3D), uPlot (charts), `@msgpack/msgpack` | Viewer UI. Built in a Node stage and served as static files by `zai-server`. |

### Repository layout

```
zai/
  Cargo.toml                 # Rust workspace
  crates/
    zai-sim/                 # core simulation (no I/O)
      src/{config,map,physics,doors,food,noise,vision,obs,reward,env}.rs
      benches/step.rs        # criterion benchmark
    zai-py/                  # PyO3 bindings -> python module `zai_sim`
    zai-server/              # axum + tonic server
  proto/
    zai/v1/agent.proto       # gRPC agent API
  python/
    pyproject.toml           # uv-managed; packages below
    zai_env/
    zai_rl/
      algos/{ppo_human.py, mappo_zombie.py}
      models/{encoders.py, human.py, zombie.py, critics.py}
      league/{pool.py, elo.py, scheduler.py}
      curriculum.py
      bots/{scripted_human.py, scripted_zombie.py}
      metrics.py
      train.py               # entrypoint
    zai_agent/
    arena/
    tests/
  web/
    src/{topdown/, fps3d/, charts/, net/}
  configs/
    env/default.yaml         # PRD values
    curriculum/default.yaml
    train/default.yaml
  docker/
    server.Dockerfile
    trainer.Dockerfile
    arena.Dockerfile
    dev.Dockerfile           # toolchain image for builds/tests
  compose.yaml
  compose.gpu.yaml           # GPU override (NVIDIA)
  Makefile                   # wraps `docker compose run ...`
  docs/ARCHITECTURE.md
```

Configuration: YAML files (`configs/env/`) merged in Python and validated by the Rust `serde` schema (`deny_unknown_fields`), which is the single source of truth; Python passes configs to Rust as JSON. Environment-variable overrides are applied by Rust. The PRD-mandated variables are `ZAI_ZOMBIE_COUNT` (default 20) and `ZAI_FOOD_COUNT` (default 120).

---

## 3. Environment specification

### 3.1 Time

| Parameter | Value | Reason |
|---|---|---|
| Physics tick | 10 Hz (`dt = 0.1 s`) | Human moves 0.1 m/tick, zombie 0.07 m/tick; relative closing speed 0.17 m/tick is far below the 0.6 m contact distance, so no tunneling. |
| Decision rate | 2 Hz (action repeat 5 ticks) | One decision per 0.5 s keeps horizons tractable: the 90 s hunger cycle is 180 decisions. |
| Episode cap | 20 min sim time = 2400 decisions (configurable) | Truncation, not termination: value is bootstrapped. |
| Discount | `gamma = 0.995` (effective horizon ~200 decisions = 100 s) | Covers one hunger cycle. |

### 3.2 World geometry

- Map: 500 x 500 m, solid boundary (entities are clamped).
- Entities are circles of radius 0.3 m. Human-zombie contact (`distance <= 0.6 m` with line of sight, so touching through a wall does not count) kills the human. Zombie-zombie overlap is resolved by a soft push (no blocking deadlocks).
- Houses: 10, each a 12 x 8 m rectangle with wall segments; a 1.5 m door gap at the center of the front wall and of the back wall (opposite walls). Placement: stratified 5 x 2 grid (cells 100 x 250 m), house center jittered uniformly within +/-30 m of the cell center, orientation in {0, 90, 180, 270} degrees, regenerated per episode from the seed. This satisfies "uniform distribution" while guaranteeing spacing.
- Doors: a door is a wall segment that is solid when closed. Initial state: both doors open. The human can close an open door when within 2.0 m of it; that door closes and the *other* door of the same house opens (PRD rule). A door cannot be closed while any entity overlaps the doorway. Doors cannot be opened directly. Consequence: after the first close, every house has exactly one open door, so houses are chokepoints, never sealed refuges.
- Food: `ZAI_FOOD_COUNT` packages placed uniformly at random (rejection-sampled outside walls, at least 5% placed inside houses). Respawn is on by default: each package picked up is replaced by a new one at a uniformly random valid position after `food_respawn_interval_s` (default 60 s; set `null` to disable), keeping the map population at `ZAI_FOOD_COUNT`. The interval is one of the M2 balance sweep parameters.
- Entity-entity and entity-food queries are brute force (at most 64 zombies and 128 food, cheaper than maintaining a spatial hash); walls are culled per house by its bounding circle.
- Grid for other house counts (curriculum): the `cols x rows` grid with the fewest empty cells, then the most square (10 -> 5 x 2, 3 -> 3 x 1, 6 -> 3 x 2); jitter is reduced if a cell is too small.

### 3.3 Human rules

- Spawn: random position at least 150 m from every zombie; inventory 0; hunger timer 90 s.
- Speed: `1.0 * max(0, 1 - 0.2 * carried)` m/s.
- Hunger: timer decreases continuously. When it reaches 0: if `carried >= 1`, one package is consumed automatically (`carried -= 1`, timer reset to 90 s); otherwise the human dies of starvation.
- Pickup is an explicit action (food within 1.5 m), which makes the 100 m pickup noise a choice.
- No attack, no drop action (see section 7).

### 3.4 Zombie rules

- Count `ZAI_ZOMBIE_COUNT`; during training sampled per environment group from a range (section 4.4) so the policy generalizes across counts.
- Speed 0.8 m/s, equal to a human carrying one package (PRD originally 0.5 m/s, raised by the user to 0.7 after the M2 balance sweep and to 0.8 on 2026-12-01 after `league-s0small-short8`, section 4.8.9; everything measured before that date used 0.7), cannot interact with doors, blocked by walls and closed doors.
- Spawn: uniform random, at least 150 m from the human.
- Zombies are silent (they emit no noise; the human has no hearing).

### 3.5 Noise model

| Event | Radius | Emission |
|---|---|---|
| Human walking | 10 m | Once per decision step in which the human moved > 0.05 m, at the end position. |
| Food pickup | 100 m | On each successful pickup. |
| Door close | 200 m | On each successful close, at the door position. |
| Spawn | whole map | Rule adopted on 2026-12-01 after `league-s0small-short9` (4.8.9; `noise.spawn_noise`, on by default, `false` restores the earlier behavior): one food-pickup noise at the human's spawn position when the episode starts, heard by every zombie whatever the distance (not capped by the hearing radius) and delivered before the first decision. |

A zombie hears an event iff `distance(zombie, source) <= min(event_radius, hearing_radius=300)`. Walls do not attenuate. Source position is exact by default; `noise_localization_sigma` (fraction of distance, Gaussian) is available as a curriculum knob.

### 3.6 Observation spaces

All coordinates are world-frame deltas normalized by the stated range. Variable-size sets are fixed-size padded slots sorted by distance with a validity mask. Encoding lives in Rust (`obs.rs`) and is shared by trainer and server.

The tables below are layout **v1** (current code). Where they say `/500`, the code divides by `map_size_m` (500 only at S2), and the zombie `episode time fraction` is `t / episode_cap_s`. Layout **v2** (constant normalization, house `valid` flags, wall distances; human 608, zombie 276, state 1144) is planned for M6 in section 4.8.2 and replaces these tables when implemented.

**Human actor observation** (flat `float32[584]`, plus action mask):

| Block | Shape | Features |
|---|---|---|
| Self | 16 | `x/500, y/500`, heading sin/cos, velocity `vx, vy` (m/s), `carried/5`, one-hot carried bucket {0,1,2,3,4,5+} (6), `hunger_timer/90`, inside-house flag, time since last own noise / 30 s |
| Visible zombies | 32 x 6 | `dx/100, dy/100, dist/100, vx/0.7, vy/0.7, valid` (within 100 m and line-of-sight) |
| Visible food | 16 x 4 | `dx/100, dy/100, dist/100, valid` |
| Houses (all 10) | 10 x 12 | `dx/500, dy/500`, rotation sin/cos, front door `dx, dy` /500, back door `dx, dy` /500, front closed, back closed (last observed state), door state currently visible, human inside this house |
| Ray cast | 64 x 3 | 64 rays over 360 degrees, range 100 m: `hit_dist/100`, hit-is-wall, hit-is-closed-door |

Vision is a 120-degree frontal cone around the heading (`human.vision_fov_deg`, adopted after the M2 balance sweep; 360 restores omnidirectional vision): with a field of view below 360 degrees, zombies, food and doors are only seen inside the cone around the heading, the 64 rays are spread across that cone instead of 360 degrees, and the critic's `sees_human` flag uses the same test), radius 100 m, occluded by walls and closed doors (LOS segment test). The heading is the direction of the last movement action; the human has no separate look action, so it turns its view by moving.

**Zombie actor observation** (per zombie, flat `float32[252]`):

| Block | Shape | Features |
|---|---|---|
| Self | 12 | `x/500, y/500`, heading sin/cos, `vx, vy`, inside-house flag, blocked-last-tick flag, time since last heard event / 30 s, `num_zombies/64`, episode time fraction, bias 1.0 |
| Heard noise buffer | 8 x 9 | FIFO of last 8 heard events (max age 30 s): `dx/300, dy/300, dist/300`, type one-hot {walk, pickup, door} (3), `age/30`, `fresh` (heard during the last decision step), `valid`. Consecutive walk events overwrite the newest walk slot if it is < 2 s old, so walking does not flush door/pickup events. |
| Peer zombies | 8 x 5 | 8 nearest zombies within 50 m: `dx/50, dy/50, dist/50, same-house flag, valid` |
| Houses (all 10, static map) | 10 x 8 | `dx/500, dy/500`, rotation sin/cos, front door `dx, dy`, back door `dx, dy` (door *state* not observed) |
| Proximity rays | 16 x 3 | 16 rays, range 10 m: `hit_dist/10`, hit-is-wall, hit-is-closed-door (local navigation sense, "touch") |

Zombies never observe the human directly; they only learn where the human is through noise.

**Global state for critics** (privileged, training only, `float32[1144]` padded): human (16: pos, velocity, carried, hunger, inside house id), zombies 64 x 8 (pos, velocity, inside-house, valid, distance to human, LOS-to-human flag), food 128 x 4 (pos, valid, inside-house), houses 10 x 10 (pos, rotation, door positions, door states), time features 4. The zombie critic additionally receives the evaluated agent's own actor observation (agent-specific global state, as in MAPPO).

### 3.7 Action spaces

Discrete, world-frame (consistent with world-frame observations; episodes are augmented with random 90 degree map rotations/flips).

| Agent | Space | Meaning |
|---|---|---|
| Human | `MultiDiscrete([17, 3])` | Head 1: 16 movement directions (22.5 degree steps) or stay. Head 2: `none`, `pickup`, `close_door`. Invalid choices are masked (`pickup` without food in 1.5 m; `close_door` without an open closable door in 2 m). Interaction executes before movement in the step. |
| Zombie | `Discrete(17)` | 16 directions or stay. |

Movement always uses the full available speed (the PRD defines a single walking speed). Wall contact uses slide resolution (the blocked component of the displacement is removed).

### 3.8 Rewards

Human (per decision step):
- `+0.005` per decision survived (= 0.01 per second).
- `-1.0` on death (caught or starved).
- Curriculum stages S0-S1 only: potential-based food shaping `F = gamma * Phi(s') - Phi(s)` with `Phi = -0.5 * [hunger_timer < 30 s] * min(dist_to_visible_food, 100)/100`, annealed to 0 before S2. Potential-based, so it does not change the optimal policy. **Replaced in M4:** the first pilot stayed at 0% survival for 650 k steps, and the formula had two flaws: with a negative potential and `Phi(terminal) = 0`, dying paid a bonus of up to `+scale` (cancelling most of the -1 death penalty), and picking up the nearest food lowered the potential (the target disappears). The implemented potential is `Phi = scale * (min(hunger + 90 * carried, 180) / 180 + 0.25 * proximity)`, `proximity = 1 - dist_to_nearest_visible_food / 100` (0 when none is visible): non-negative, so termination never pays; a pickup is worth about `+0.25 * scale` at the moment of pickup (reserve +0.5 minus the lost proximity of at most 0.25); eating from the inventory leaves it unchanged. S0 uses scale 1.0, always on (`human_food_shaping`, `human_food_shaping_reserve_s` in the config). The zombie distance potential has the same negative-potential issue (a starvation ending pays zombies up to `+scale * dist / map`); to be revisited in M5.

Zombies (shared team reward, identical for all zombies):
- `+1.0` to every zombie when any zombie catches the human.
- `-0.002` per decision (pressure to hunt rather than idle).
- Starvation of the human gives zombies nothing (their PRD objective is "find and attack", so starvation is not their win).
- Curriculum stages S0-S1 only: potential-based shaping on `Phi = -min_zombie_distance_to_human / 500` (privileged, computed in the env, never in the actor input), scale 0.5, annealed to 0 before S2. **Replaced in M5** by a non-negative per-zombie potential (section 4.6): `Phi_i = c * (1 - min(d_i, 100) / 100)`, `c` on a catch and 0 on starvation; S0 also sets the step penalty to 0.

Reward-hacking review:
- **Human hoarding**: self-limiting (1 package already makes the human as slow as the zombies, 0.8 m/s, and 2 make it slower, 0.6; 5 freeze it); the pickup action is explicit, so there is no automatic trap. Tracked via the "carried distribution" metric.
- **Human freezing in silence**: legitimate "noise discipline" tactic, bounded by starvation (at most `(carried + 1) * 90 s`). Not a hack, but it can create a degenerate equilibrium if zombies never hear anything (section 8).
- **Zombies camping food/houses**: legitimate ambush tactic. The per-step penalty is small enough not to forbid it.
- **Shaping exploits** (e.g. zombies orbiting at constant distance): prevented by using potential-based shaping only and removing it entirely in S2.
- **Truncation bias**: truncated episodes bootstrap `V(s_T)`; treating truncation as death would teach the human that minute 20 is fatal.

### 3.9 Episode termination

| Condition | Type | Human | Zombies |
|---|---|---|---|
| Human contact with a zombie | terminal | -1.0 | +1.0 each |
| Hunger timer 0 with no food | terminal | -1.0 | 0 |
| 20 min sim time | truncation | bootstrap | bootstrap |

All agents end together. `VecEnv` auto-resets finished environments and returns the final observation in `info` for bootstrapping.

---

## 4. Training approach

### 4.1 Algorithms

**Human: recurrent PPO with an asymmetric (privileged) critic.**
- Actor: per-type entity encoders (MLP 64 per zombie/food/house slot, masked mean + max pooling), circular 1D conv over the 64 rays (2 layers, 32 channels), concat with self features, MLP 256, **GRU 256**, two categorical heads with masking. About 0.45 M parameters.
- Critic: separate network on the global state (entity self-attention, 2 layers, 64 dims, 4 heads, then MLP 256). Not shared with the actor, so privileged information cannot leak into the policy.

**Zombies: MAPPO (recurrent, parameter sharing, centralized critic, decentralized execution).**
- One actor network shared by all zombies: encoders as above, MLP 128, **GRU 128**, 17-way categorical head. About 0.15 M parameters. No agent ID input (zombies are homogeneous; symmetry breaking comes from different observations and sampling).
- Centralized critic: attention over global state + the agent's own observation embedding, outputs a per-agent value.
- No explicit communication channel by default. Coordination emerges from the shared policy, the centralized critic, peer observation within 50 m and the common signal (all zombies in range hear the same event). An optional learned 4-dim broadcast message to zombies within 50 m is planned as an ablation (section 8).

Why this pairing: the human is a single agent with rich vision, so plain PPO with memory is the right tool. Zombies are many homogeneous agents with a team reward, where MAPPO with shared parameters and a centralized critic is the strongest simple baseline (Yu et al. 2022) and scales to variable counts. Both are on-policy, so they share one rollout loop.

**Hyperparameters (starting point):** Adam lr `3e-4` (linear decay), clip 0.2, `gamma 0.995`, GAE `lambda 0.95`, entropy `0.01 -> 0.001`, 4 epochs (zombies 3), 8 minibatches, grad clip 0.5, value normalization (running mean/std), rollout 128 decisions per env, BPTT chunk 64 with stored hidden states at chunk start. Batch at E=1024: 131 k human transitions and ~1.3 M zombie transitions per iteration (10 zombies).

**Library choice:** custom PyTorch implementation (CleanRL-style) instead of RLlib/TorchRL. The co-training scheduler, opponent pools, mixed learning/frozen policies per env group and the batched Rust env do not fit framework abstractions cleanly, and both algorithms together are ~1.5 k lines. Alternatives considered: RLlib multi-agent (supports PettingZoo and policy mapping, but heavy and slow to iterate), TorchRL MAPPO, Sample Factory (fast, but weak multi-team support). The PettingZoo wrapper keeps those options open.

**As implemented in M4 (human only):** `python/zai_rl/` (`models/human.py`, `algos/ppo_human.py`, `envs.py`, `train.py`, config `configs/train/human_s0.yaml`). Differences from the plan above: the human critic is an MLP over the global state (512-256) instead of entity self-attention (revisit if the value fit is poor); the actor uses `nn.GRU` over whole BPTT chunks, running the encoders once over all steps and splitting the GRU only where an episode restarts (4-5x faster update than a per-step `GRUCell` loop on CPU, verified equal by a test); the actor has ~0.69 M parameters. Training envs are one `VecEnv` group per zombie count (S0: 2, 3, 4), with zombies played by the Python scripted bots. Curriculum stage configs (`configs/env/s0.yaml`) are loaded without the `ZAI_ZOMBIE_COUNT` / `ZAI_FOOD_COUNT` overrides, which apply to live matches and full-spec runs. Evaluation every 10 iterations plays 64 episodes against scripted zombies (3 zombies) and reports `eval/survived` next to `eval/baseline_survived` (scripted human). Measured S0 baselines (256 episodes): scripted human survives the 5 min cap in 80-85% of episodes (2-4 zombies), random human 0%. CPU pilot throughput (Apple Silicon, 128 envs, 4 torch threads): ~2.2 k env steps/s, dominated by the PPO update (~5 s per 16 k-step iteration vs ~2 s of rollout). **GPU run `human-s0-gpu1` (P100, `configs/train/human_s0_gpu.yaml`, 1024 envs, 2026-11-24):** 200 M env steps in 8770 s (2 h 26 min), ~23-26 k env steps/s end-to-end (~5.3 s per 131 k-step iteration). Evaluation (128 episodes, 3 scripted zombies) went from 0% survival (98% starved) to above the 82.8% baseline at iteration 139 (18 M steps, ~12 min) and finished at 96.9-98.4% survived, 0.8-2.3% caught, 0.8% starved (peak 99.2%). Ten exported replays of the final checkpoint (`python -m arena.export_replays`): 9 survived the 5 min cap, 1 caught at 155 s. M4 acceptance (survival above the scripted human baseline on S0) is met.

### 4.2 Rollout and process topology

One trainer process, one GPU. Each iteration:
1. Rust `VecEnv.step()` on CPU (all cores).
2. Batched GPU inference for all humans and all zombies (two forward passes).
3. After 128 decisions: compute GAE, run PPO update for the human and MAPPO update for the zombies (sequentially on the same GPU).

The two learners have separate networks, optimizers, checkpoints and metrics, so they are logically the "two trainers" of the PRD while avoiding cross-process lockstep, which would halve throughput.

### 4.3 Co-training schedule

Simultaneous training with an opponent pool. Environments are split into groups:

| Group | Share | Human policy | Zombie policy | Who learns |
|---|---|---|---|---|
| A | 50% | latest | latest | both |
| B | 25% | latest | sampled snapshot | human |
| C | 25% | sampled snapshot | latest | zombies |

- Snapshots saved every 20 M env steps per side to `/checkpoints/{human,zombie}/`. Pool capped at 50 per side (oldest evicted, but scripted bots and every 10th snapshot kept permanently).
- Sampling: prioritized fictitious self-play (PFSP), weight `p * (1 - p)` with `p` = current side's recent win rate against that snapshot, so training focuses on opponents it neither always beats nor always loses to.
- Scripted bots are always in the pool: *scripted zombie* (walk to the most recent heard event, else random waypoint wander), *scripted human* (flee visible zombies closer than 30 m, go to the nearest visible food while carrying fewer than 2 packages, else walk to a random house). The original "food when hunger < 45 s and carrying 0" rule starved: visible food can be 100 m (100 s) away.
- Imbalance guard: if one side's win rate in group A stays above 85% for 3 consecutive evaluations, the losing side gets an extra update epoch per iteration and the winning side's lr is halved until it recovers.
- Made concrete for M6 in sections 4.8.4-4.8.5: frozen opponents in resident slots with leases (an opponent never changes inside an episode), snapshot storage under `/checkpoints/league/<run_id>/pool/`, a 20% scripted share, and a proposed change of the PFSP weight to `(1 - p)^2` + 10% uniform (decision D4).

### 4.4 Curriculum

Stages are advanced by gates measured in the arena against the fixed scripted bots and the previous stage's best checkpoints.

| Stage | Map | Houses | Zombies (sampled) | Food | Cap | Shaping | Gate to advance |
|---|---|---|---|---|---|---|---|
| S0 | 150 x 150 | 3 | 2-4 | 20 | 5 min | on | Human beats scripted zombies (> 60% survive cap); zombies catch scripted human > 60% |
| S1 | 300 x 300 | 6 | 4-8 | 30 | 10 min | on, annealing | Same gates, plus group-A outcome between 25% and 75% |
| S2 | 500 x 500 | 10 | 6-16, eval at `ZAI_ZOMBIE_COUNT` | `ZAI_FOOD_COUNT` | 20 min | off | Final PRD spec |

Within a stage, `noise_localization_sigma` goes 0 -> 0.05. Starting houses/food counts scale with area so densities stay close to S2.

**Revised for M6 (section 4.8.1, proposed):** the curriculum starts at the warm-up stage `s0_small`; the gates become relative to scripted baselines measured at stage start (the absolute "> 60% caught" S0 zombie gate is out of reach: learned zombies caught 1-3.6% on S0), plus balance, forgetting, Elo and exploitability conditions; S0 trains with 4/6/8 zombies; S1 gets 45 food and 8/12/16 zombies. The S2 range above (6-16) predates the default of 20 zombies and should be revisited in M8 (e.g. 12-24 around `ZAI_ZOMBIE_COUNT`). Since 2026-12-02 (section 4.10) S1 is the verdict map and S2 is optional.

Budget estimate: S0 ~200 M env steps, S1 ~500 M, S2 1-3 B. At ~70 k env steps/s (section 5.1) that is roughly 1 h, 2 h and 4-12 h respectively on one GPU plus 16-32 CPU cores. On the target P100 server (24 cores, 64 GB RAM) the estimate stays at ~60-100 k env steps/s end-to-end, so S2 takes roughly 3-14 h; measure in M4 before committing to S2 budgets. **Measured in M4:** ~25 k env steps/s end-to-end on the P100 with 1024 envs and 20 simulation threads (section 4.1), about 3x below the estimate, so S1 takes ~6 h and S2 ~11-33 h at the current throughput. Where the time goes (rollout with CPU inference vs the PPO update on the GPU) has not been profiled yet; do it before S1/S2 budgets are committed.

### 4.5 Evaluation

Run by the arena every 20 M env steps, on fixed seeds (500 episodes per matchup), at the PRD spec (S2) unless stated. (Since 2026-12-02 the final verdict is measured on S1, not S2: section 4.10.)

- **Fixed-opponent evaluation:** latest human vs scripted zombies and vs a frozen "reference" zombie checkpoint per stage; latest zombies vs scripted human and vs a reference human.
- **Elo:** match outcome is zombie win (catch), human win (survives cap) or draw (human starves). Cross-play between the last 10 snapshots of each side and the scripted bots (anchored at Elo 1000). Reported as Elo curves per side. (Section 4.8.6: cross-play is bipartite, so only one anchor can be fixed; the plan anchors the scripted zombies at 1000 and reports the scripted human's rating as a measured value.)
- **Exploitability probe** (every 200 M steps): train a fresh best-response for 20 M steps against the frozen latest opponent; a large gap means the latest policy is exploitable (cycling).

Tactic metrics (logged per evaluation, these show *what* is learned, not just reward):

| Side | Metric | Definition |
|---|---|---|
| Human | Survival time distribution | median, p10, p90; split by cause of death |
| Human | Food efficiency | packages eaten / picked; mean carried; fraction of time with `carried >= 3` |
| Human | Noise discipline | noise events per minute by type; pickups made while a zombie is within 100 m |
| Human | Door usage | closes per episode; *defensive closes* (a zombie within 30 m of the closed door at close time); escapes via the opposite door within 20 s |
| Human | House usage | fraction of time inside houses; zombie distance when entering |
| Zombies | Catch rate, time to catch | per zombie count |
| Zombies | Noise response | latency from a heard event to movement toward it; fraction of zombies that respond vs stay as sentinels |
| Zombies | Search dispersion | mean pairwise distance while no event heard in 30 s (spread-out search vs clumping) |
| Zombies | Encirclement | for zombies within 50 m of the human, max angular gap; encircled if < 120 degrees; fraction of catches preceded by encirclement |
| Zombies | Flanking | distinct approach sectors (8 sectors) of the 3 nearest zombies in the 30 s before a catch |
| Zombies | Door coverage | while the human is in a house, fraction of time both doors have a zombie within 10 m |

Baselines for every metric come from the scripted bots and random policies; "emergent tactics" means sustained improvement over those baselines, not just reward growth.

### 4.6 M5 plan: zombie training

Decisions accepted by the user (2026-11-24): zombie step penalty 0 on S0; per-agent distance shaping (team `min` kept for ablation); train against the scripted human only, with the frozen M4 human as an evaluation opponent; acceptance relative to the measured scripted-zombie baseline (the S0 gate of section 4.4 to be revisited in M6); observation normalization by `map_size_m` kept until M6 (fix it before S1, since changing it now invalidates the M4 checkpoint used as an evaluation opponent).

**As implemented (code for pilot stages 1-3):** `crates/zai-sim` (`Env::zombie_potentials`, `Env::zombie_rewards`, `reward.zombie_distance_shaping_range_m` / `_mode`; `StepResult.zombie_reward` is now only the team part), `python/zai_rl/` (`algos/common.py`, `algos/mappo_zombie.py`, `models/zombie.py`, `envs.ZombieTrainingEnv`, `policy.RecurrentZombiePolicy`), configs `configs/train/zombie_s0{,_gpu}.yaml`, `make train-zombie{,-gpu}`. Differences from the plan below: the entrypoint is a separate module `zai_rl.train_zombie` instead of a `side` switch in `train.py` (the human path stays untouched); `HumanTrainingEnv` was kept and `ZombieTrainingEnv` added next to it (shared `group_sizes`), to be merged into one `MatchTrainingEnv` for M6; minibatches split the sequences with `tensor_split` because the agent count depends on the group split (256 envs give 767 agents); the actor uses 32-unit entity encoders and a 64-unit ray projection (0.17 M parameters). Diagnostics added for the pilot: `train/nearest_zombie_m` (mean human-to-nearest-zombie distance over the rollout, from the global state) and episodes recorded during training (`replay_every`, watched per run in the viewer). The stage 2 sanity run against `RandomHuman` was dropped: the random human starves at ~90 s in every episode and almost never makes a sound louder than walking (10 m), so zombies have nothing to hear (2 M steps on the CPU pilot: 0% caught, scripted zombies 0.3%). First CPU measurement (64 episodes per count): scripted zombies catch the scripted human in 6.8% of S0 episodes (2 zombies 1.6%, 3 zombies 6.2%, 4 zombies 12.5%), random zombies 0%; the trainer measures it again at startup with 256 episodes per count.

**GPU run on S0 and warm-up stage `s0_small` (2026-11-24):** `zombie-s0-gpu1` plateaued at 1-3.6% caught (baseline 4.3% [3.1, 6.0]) and a nearest-zombie distance of ~44 m over its first 35 M steps, and was stopped. Diagnosis (user observation, consistent with the mechanics): the scripted human takes long to pick its first package, and until it does the only sound it makes is walking (10 m), so zombies have nothing to localize; and with a 50 m spawn distance most of the episode is spent where the distance potential barely changes. Warm-up stage `configs/env/s0_small.yaml`: 75 m map, 3 houses, 50 food with 3 packages within 15 m of the human's spawn (new `food_near_spawn_count` / `food_near_spawn_radius_m`, default 0, which leaves maps and replays unchanged), spawn distance 25 m. Scripted baseline there (256 episodes per count): caught 12.1% / 16.0% / 14.8% with 2 / 3 / 4 zombies, starved 33% / 28% / 23% (the scripted human flees more than it forages when zombies are always close). The run `zombie-s0small-gpu1` (`configs/train/zombie_s0small_gpu.yaml`) has no frozen-human evaluation, because observations are normalized by map size and the M4 human was trained on 150 m. **Result (2026-11-24, 200 M env steps in 12 672 s, ~16 k env steps/s):** eval catch rate against the scripted human went from 1.8% to 96.6% (93.8% / 96.9% / 99.2% with 2 / 3 / 4 zombies; peak 98.2%) against a 14.3% scripted-zombie baseline, mean episode length 83 s, starved 3%. M5 acceptance is met on `s0_small` (not on S0, where `zombie-s0-gpu1` stays below the baseline). This team is the frozen zombie opponent of the fine-tunes in section 4.7.

**Data layout: flat agent axis, no padding.** Each env group has a fixed zombie count, so the total number of zombie agents `A = sum_g E_g * N_g` is constant for the whole run (S0, E=1024, counts 2/3/4: A ~ 3072). Zombie tensors are `[A, 252]` with a static `agent_env [A]` index (and `agent_slot [A]`). Rollout buffers are `[T, A, ...]`, so `gae()`, the `[T, E] -> [chunks*E, L]` BPTT reshape and the `h0` storage of `ppo_human.py` apply unchanged with `E` replaced by `A`. Per-env arrays (`done`, `state`) are broadcast with `agent_env`. This replaces the "pad to `N_max` with a validity mask" sketch of section 5.1; `zombie_valid` is all-true inside a group and is only asserted.

**Reuse and new code (mapped onto M4):**

| Piece | M4 code | M5 action |
|---|---|---|
| GAE, `RunningMeanStd`, `EpisodeStats`, `save_checkpoint`, BPTT reshape, clipped PPO loss | `algos/ppo_human.py` | Move to `algos/common.py`; `HumanPPO` imports them (no behavior change, existing tests must pass). |
| GRU over segments split at episode starts | `HumanActor.sequence` | Extract `run_gru_segments(gru, x, h0, starts)` into `models/encoders.py`; used by both actors. |
| `SetEncoder`, `RayEncoder`, `mlp` | `models/encoders.py` | Reused as is (16 zombie rays -> 4 conv positions). |
| Env groups + fixed opponent | `envs.HumanTrainingEnv` | Generalize to `MatchTrainingEnv(groups, human_factory=None, zombie_factory=None)`: the side without a factory is supplied by the caller; `step()` returns both sides' views (human `[E]`, zombies flat `[A]` including `final_zombie_obs` / `final_state` regrouped). `HumanTrainingEnv` stays as a thin wrapper. This is also the M6 group A/B/C structure. |
| Actor | `models/human.py` | New `models/zombie.py`: `ZombieActor` (self 12 + `SetEncoder` over heard 8x9 / peers 8x5 / houses 10x8 with valid masks + `RayEncoder` 16x3 -> MLP 128 -> GRU 128 -> 17 logits, no mask, no agent id), `step` and `sequence` with the same equivalence test as the human. |
| Critic | `HumanCritic` (MLP on state) | `ZombieCritic`: agent-specific global state `concat(state[agent_env], own_obs)` = 1396 -> 512 -> 256 -> 1, per-agent value. Store `state` per env `[T, E, 1144]` (0.6 GB at E=1024) and gather at update time, not per agent (2.2 GB). |
| Algorithm | `HumanPPO.collect/update` | New `algos/mappo_zombie.py` `ZombieMAPPO`: per-agent rewards, per-agent GAE and values, advantage normalization per minibatch over agents, value normalization, truncation bootstrap from `final_zombie_obs` + `final_state`; hyperparameters as section 4.1 with 3 epochs, 8 minibatches, `hidden 128`. |
| Entrypoint | `train.py` (human only) | `TrainConfig.side: human | zombie` plus `opponent` and `mappo` sections; checkpoints under `/checkpoints/zombie/<run_id>/`; `MetricsLogger(run_id, "zombie")` (the server already accepts `zombie`). Configs `configs/train/zombie_s0.yaml` (CPU pilot, 256 envs) and `zombie_s0_gpu.yaml` (1024 envs, 20 sim threads); Makefile `train-zombie`, `train-zombie-gpu`. |
| Eval policy wrapper | `policy.RecurrentHumanPolicy` | New `RecurrentZombiePolicy(actor, num_envs, num_zombies)`: `act([E, N, 252]) -> [E, N]`, `reset(done)` clears the N hidden states of finished envs; `from_checkpoint`. |
| Replays | `arena/export_replays.py` (human checkpoint only) | Add `--zombie-checkpoint` and `--human {scripted,random,checkpoint}`; `record_episode` is already policy-agnostic; replay field `zombies: "policy"` (`ReplayAgent::Policy` exists). |

**Rewards for M5 (replace the section 3.8 zombie shaping):**
- Distance potential, per agent: `Phi_i(s) = c * (1 - min(d_i, D) / D)` with `d_i` the distance of zombie `i` to the human, `c = 0.5`, `D = 100 m` (a constant, so the per-meter signal does not change with the map size). Non-negative. Terminal potentials: `Phi_i(Caught) = c` (the value at `d = 0`) for every zombie, `Phi_i(Starved) = 0`; truncation uses the real `Phi_i(s_T)` and bootstraps. Per episode the shaping sums to `gamma^T * Phi_T - Phi_0`: a starvation ending adds nothing beyond the policy-independent `-Phi_0`, a catch adds an aligned bonus `+c * gamma^T` (catch effectively worth up to 1.5), so neither ending can be exploited. The current formula (`-scale * min_d / map_size`, terminal 0) paid up to `+0.5 * 212 / 150 ~ +0.71` on S0 for a starvation ending. The `(gamma - 1) * Phi` term costs at most `0.0025` per decision when close without catching, which pushes towards closing the gap (aligned), unlike the old negative form, which paid for staying far. Implemented in Rust (`Env::zombie_potential` per agent); `VecEnv` returns `zombie_reward [E, N]`; the team mode (nearest zombie) stays as `zombie_distance_shaping_mode: team_min` for ablation.
- `zombie_step_penalty: 0` on S0. With `-0.002` per decision and a low catch probability, continuing is worth about `-0.002 / (1 - 0.995) = -0.4`, while a starvation ending is worth 0, so making the human starve is worth ~40% of a catch, which turns into a food-guarding objective that the PRD does not ask for. `gamma` already gives zombies a preference for early catches.
- Catch `+1.0` shared by every zombie, unchanged.

**S0 configuration:** `configs/env/s0.yaml` as in M4 (150 x 150 m, 3 houses, 20 food, 5 min cap, spawn distance 50 m, 120-degree human field of view, zombies 0.7 m/s), training counts 2/3/4 in equal groups, opponent `ScriptedHuman` (reserve 2, flee 30 m).

**Baseline and acceptance:** the scripted-zombie catch rate against the scripted human on S0 has not been measured (M4 only logged the human's 82.8% survival). The trainer measures it at startup: `arena.matches.play` with scripted human vs scripted zombies, 256 episodes per count (2, 3, 4) on fixed seeds, reporting `eval/baseline_caught` per count and pooled with a Wilson 95% interval; random zombies are logged as the floor. Evaluation every 10 iterations uses the same seeds (paired). Acceptance: pooled learned catch rate above the baseline with non-overlapping 95% intervals (at 768 episodes and p ~ 0.1 the interval is about +/-2.1 points). Also reported, not gating: catch rate against the frozen M4 human (`human-s0-gpu1` latest), time to catch, starved share, mean nearest-zombie distance.

**De-risking before the GPU run:**
1. Tests (CPU, minutes): `ZombieActor.sequence` equals repeated `step` with resets; flat-agent regrouping round-trip; per-agent GAE stops at env done; truncation bootstrap uses `final_zombie_obs`; Rust rule tests for the potential (starvation ending pays 0, catch step pays `+1 + gamma * c - Phi`).
2. Sanity run against `RandomHuman` (noisy, no fleeing), 128 envs, 2 M env steps (~15 min on the pilot): catch rate must clearly exceed scripted zombies vs random human.
3. Pilot against the scripted human, 256 envs, 5-10 M env steps: go if the mean nearest-zombie distance falls, critic explained variance > 0.2 and `eval/caught` trends above the baseline.
4. Read `perf/rollout_s` / `perf/update_s` of `human-s0-gpu1` (already logged) before the long run. Expected GPU throughput ~15-25 k env steps/s (45-75 k agent steps/s; the simulation cost equals M4 because `VecEnv` always encodes all observations; the update handles 3x more transitions with a smaller network), so 200 M env steps take ~2.5-4 h.

### 4.7 Fine-tunes against frozen opponents (first co-training step)

Before the M6 scheduler (section 4.3) exists, co-training is approximated by hand: each side continues from its best checkpoint against the other side's frozen latest policy, alternating. All runs are on `s0_small` on the GPU server.

**Mechanism.** Both trainers accept `opponent: policy` with a checkpoint of the other side (`zombie_checkpoint` in `zai_rl.train`, `human_checkpoint` in `zai_rl.train_zombie`) and an `init_checkpoint` of their own side. `init_checkpoint` loads actor, critic and `value_rms` but starts a fresh optimizer and fresh step/iteration counters, unlike `--resume`. Frozen recurrent opponents clear the hidden state of finished envs (`reset(done)` in `HumanTrainingEnv.step`), and the frozen human factory shares one actor across all env groups. The starting point is evaluated and logged at step 0, so the eval curves start at the inherited performance. With a policy opponent, the eval runs against the training opponent (`eval/*`) and also against the scripted bot of the other side (`eval_scripted/*`) to detect forgetting. The baselines change meaning: `eval/baseline_survived` of the human fine-tune is the scripted human against the frozen zombies, and `eval/baseline_caught` of the zombie fine-tune is still the scripted zombies against the training opponent (the frozen human). Fine-tunes use a lower learning rate (human 1e-4, zombies 1.5e-4) and entropy (0.005 -> 0.001) so the start does not wash out the pretrained policy. Training replays and exported models use the largest trained zombie count (`stage_name` ignores `zombie_count` when matching a model to a stage), since the env file's own count (3 on `s0_small`) may not be one of them.

| Run (config) | Starts from | Trains against | Zombie counts | Steps (wall) | Eval vs training opponent | Eval vs scripted opponent |
|---|---|---|---|---|---|---|
| `human-s0small-ft1` (`human_s0small_ft_gpu.yaml`) | `human-s0-gpu1` (M4, trained on S0) | frozen `zombie-s0small-gpu1` | 2, 3, 4 | 88 M (96 min), `final.pt` | survived 15.6% -> 95.3% (100% at 81 M); caught 84% -> 4%; scripted human 1.6% | scripted zombies: survived 86-98% (93.0% at the end; 96.1% at the first eval), little forgetting |
| `human-s0small-z10-ft2` (`human_s0small_z10_ft_gpu.yaml`) | `human-s0small-ft1` | frozen `zombie-s0small-gpu1` | 10 | 11 M (12 min), stopped | survived 96.1% -> 97.7%; scripted human 0% | scripted zombies: 95-98% |
| `zombie-s0small-crowd-ft1` (`zombie_s0small_crowd_ft_gpu.yaml`) | `zombie-s0small-gpu1` (M5) | frozen `human-s0small-ft1` | 8, 9, 10 | 17 M (49 min), stopped, still rising | caught 18.0% -> 48.7% (z8 43.8%, z9 53.1%, z10 49.2%); scripted zombies 18.1%; mean length 267 -> 216 s | scripted human: caught 96.6-99.0%, no forgetting |

Observations:
- The M4 human transfers to `s0_small` badly: it survives 15.6% of episodes against the M5 zombies at step 0 (84% caught), but recovers to ~95-100% in ~80 M steps while staying at 86-98% (93% at the end) against the scripted zombies.
- More zombies did not help the M5 team against that human. `human-s0small-ft1` already survived 96% of episodes against 10 frozen M5 zombies at the start of `-z10-ft2`, so that run had little to learn and was stopped early.
- The crowd fine-tune is the first run where learned zombies beat a learned human clearly above the scripted baseline (48.7% vs 18.1% with 8-10 zombies). It was stopped at 17 M of the planned 100 M steps with the catch rate still rising, so the next step is to continue it (`--resume`) and then fine-tune the human against the resulting team.
- Throughput of the crowd fine-tune is ~6 k env steps/s (~54 k agent steps/s at 9 zombies on average), against ~15-16 k env steps/s for the human fine-tune and the 2-4 zombie M5 run: the zombie update scales with the agent count.
- Every step of this loop trains against a single frozen opponent, so each side can overfit to its current opponent and cycle. Comparing each new checkpoint against older snapshots of the other side is the M6 opponent pool's job (section 4.3) and is not done yet; the `eval_scripted/*` curves only guard against forgetting the scripted bots.

### 4.8 M6 plan: co-training and arena

Status: accepted (2026-11-27) with the recommended option of every decision in 4.8.11; implementation in progress. M6 replaces the manual fine-tune loop of section 4.7 with one league trainer (both learners, env groups A/B/C of section 4.3, snapshot pool with PFSP) and an arena (cross-play Elo, exploitability probe, tactic metrics) whose results reach the viewer. It is split into six sub-milestones, each runnable and testable on its own, in this order: **M6.0** throughput profiling (no behavior change), **M6.1** observation layout v2 and distilled starting checkpoints, **M6.2** Rust episode tactic counters and arena tactic metrics, **M6.3** `MatchTrainingEnv` and the league trainer, **M6.4** arena (Elo, cross-play, probe) and viewer league panel, **M6.5** curriculum gates and the full run s0_small -> S0 -> S1. The observation change comes before any long run because it invalidates every checkpoint (4.8.2); profiling comes first because it is cheap and decides how much optimization work M6.5 needs (4.8.3).

#### 4.8.1 Starting stage and curriculum gates

**Status (2026-11-27): implemented** in `zai_rl/league/gates.py` (`GateSpec`, margins per condition, `GateTracker`) and the stage loop of `zai_rl/train_league.py` (`StageSpec`, `League.advance`), full-run config `configs/train/league_m6_gpu.yaml`, new `configs/env/s1.yaml`. Gate inputs: anchors and baselines measured by the trainer (`gate_episodes` per count), `s_z` of the last guard window, forgetting from the pool's decayed training scores against this stage's snapshots older than 40 M steps, Elo from the arena's `arena.json` of the same stage (latest vs the stage starter), probe gaps from `probes.jsonl`. Probes run at a gate check only once every other condition passes and the stage's last probe is older than 50 M steps, since each takes about 20 min per side. Not implemented: the S1 shaping anneal. The arena follows the stage from `pool.json` and keeps one cross-play table per stage.

M6 starts on `s0_small`, the only stage where both sides have competent learned policies (4.6, 4.7). The S0 zombie gate of section 4.4 (catch the scripted human > 60%) is not reachable as written: on S0 the best learned zombies caught the scripted human in 1-3.6% of episodes against a 4.3% scripted baseline with 2-4 zombies, and 4.7 showed that even on `s0_small` the team needed 8-10 zombies to beat a learned human. The gates are therefore relative to baselines measured at the start of each stage on the same seeds (as M5 acceptance was), and S0 is trained with more zombies.

| Stage | Env config | Zombie counts (equal groups) | Budget (min / max env steps) | Starts from |
|---|---|---|---|---|
| `s0_small` | `configs/env/s0_small.yaml` (75 m, 3 houses, 50 food, 25 m spawn, 5 min) | 3, 6, 9 | 100 M / 300 M | distilled starters (4.8.2) |
| S0 | `configs/env/s0.yaml` unchanged (150 m, 3 houses, 20 food, 50 m spawn, 5 min) | 4, 6, 8 (was 2-4) | 100 M / 500 M | latest learners of `s0_small` |
| S1 | new `configs/env/s1.yaml`: 300 m, 6 houses, 45 food (S2 food density), 75 m spawn, 10 min cap, shaping on, annealed to 0 over the last 40% of the budget | 8, 12, 16 | 200 M / 500 M | latest learners of S0 |

Gate `G(stage)` passes when every condition holds at two consecutive arena evaluations (fixed seeds, 128 episodes per training zombie count, so 384 per matchup; `b_*` are the scripted baselines measured at stage start):

| Condition | `s0_small` -> S0 | S0 -> S1 | S1 -> S2 (reported, not required for M6) |
|---|---|---|---|
| Human anchor: latest human vs scripted zombies, survived | >= 80% | >= max(60%, `b_survived` + 10 pts) | as S0 |
| Zombie anchor: latest zombies vs scripted human, caught | >= 80% | >= max(3 * `b_caught`, `b_caught` + 15 pts), Wilson lower bound above the baseline's upper bound (at `b_caught` = 4.3%: >= 19.3%) | as S0 |
| Balance: zombie score `s_z = caught + 0.5 * starved` over group A training episodes of the last 20 M steps | within [0.2, 0.8] | within [0.2, 0.8] | within [0.25, 0.75] |
| No forgetting: each side's mean score against pool snapshots of this stage older than 40 M steps | >= 0.55 | >= 0.55 | >= 0.55 |
| Elo: each side's latest snapshot vs its stage starter | +100, bootstrap 95% intervals not overlapping | same | same |
| Exploitability probe gap (4.8.6), both sides | <= 20 pts | <= 20 pts | <= 20 pts |
| Shaping | on | on | scale 0 for the last 100 M steps |

**Superseded on 2026-12-02 (section 4.10.3):** the Elo row above (+100 over the stage starter) is replaced by "no regression, plus progress or convergence". The probe row is no longer an unconditional gate condition: a probe gap <= 20 pts is required only for a side that passes by convergence, and probes run sequentially with the trainer stopped. The S1 -> S2 column is no longer a step towards the final target: S1 is the verdict map and S2 is outside the definition of done (4.10.1).

A gate is only evaluated after the stage's minimum budget. If it has not passed at the maximum budget, the league stops (it does not advance) and reports which conditions failed; that is a user decision point, not an automatic retry. On advancing: the learners keep their weights and `value_rms` (fresh optimizers, learning-rate schedule restarted), the pool is reset to the scripted bots plus the previous stage's final snapshots (protected, tagged with their stage), win-rate statistics are reset, the scripted baselines are re-measured, and Elo restarts as a separate table per stage (ratings are not comparable across maps). The previous stage's final snapshots also become the fixed "reference" opponents of section 4.5 for the new stage.

#### 4.8.2 Observation layout v2: normalization by constants

**Status (2026-11-27): implemented** as specified below (`obs.rs`, `OBS_VERSION = 2`, scales exported to Python as `zai_env.layout.NEAR_M` / `FAR_M` / `TIME_SCALE_S`). One change from the plan: door deltas need no approximation in the adapter, because doors sit at `center +- axis_y * depth / 2` and the rotation and house depth are known, so `zai_env.legacy.adapt_v1_*` rebuild v1 exactly (checked to 1e-5 against `python/tests/fixtures/obs_v1.npz`, recorded from the v1 encoders on `s0_small`, S0 and the defaults, together with unchanged state hashes and identical scripted-bot actions). v1 checkpoints (no `obs_version` key) play as frozen policies through the adapter when given the env config; training, resuming, `init_checkpoint` and ONNX export refuse them. The server skips models whose `obs_version` (default 1) is not the simulation's. Distillation is still to do.

**Problem.** Every absolute position and house/door delta is divided by `cfg.map_size_m` (`obs.rs`: `let size = cfg.map_size_m`; section 3.6 says `/500`, which was only true at S2). A door 2 m away is 0.027 on `s0_small`, 0.013 on S0 and 0.004 on S2, so the same input means different distances on each stage, which is part of why the M4 human (S0) fell to 15.6% survival on `s0_small` (4.7). The zombie `self.time` field (`time / episode_cap_s`) has the same problem across caps of 5, 10 and 20 min.

**v2 rules.** Two constants in `obs.rs`: `NEAR_M = 100` (vision radius, shaping range) and `FAR_M = 500` (PRD map side). Deltas to static landmarks use `sat(v) = v / max(|v|, NEAR_M)` (linear up to 100 m, then a unit direction), plus a far-scale distance `|v| / FAR_M`, so precision near the agent is the same on every map and far landmarks keep their direction and distance. Absolute positions are `pos / FAR_M`. Boundary awareness comes from four wall distances `min(d, NEAR_M) / NEAR_M`. A new `OBS_VERSION = 2` constant is exported by `zai_sim`, saved in checkpoints and ONNX metadata, and checked on load (`from_checkpoint`, `export_model`, server `policy.rs`).

| Vector | Block (v1 -> v2) | v2 fields |
|---|---|---|
| Human obs (584 -> **608**) | self 16 -> **20** | `x, y` (`/500`), `wall_w, wall_e, wall_s, wall_n`, heading sin/cos, `vx, vy`, `carried`, one-hot `carried_0..5`, `hunger`, `inside`, `since_noise` |
| | zombies 32 x 6, food 16 x 4, rays 64 x 3 | unchanged (already `/vision_radius`, `/speed`) |
| | houses 10 x 12 -> 10 x **14** | `valid` (new; replaces the `abs().sum() > 0` test in the actors), `dx, dy` = `sat(center - pos)`, `dist` = `|center - pos| / 500`, rot sin/cos, `front_dx, front_dy`, `back_dx, back_dy` (`sat`), `front_closed`, `back_closed`, `door_visible`, `inside` |
| | starts | self 0, zombies 20, food 212, houses 276, rays 416 |
| Zombie obs (252 -> **276**) | self 12 -> **16** | `x, y` (`/500`), `wall_w, wall_e, wall_s, wall_n`, heading sin/cos, `vx, vy`, `inside`, `blocked`, `since_heard`, `num_zombies`, `time_left` = `(cap - t) / 1200` (replaces `t / cap`), `bias` |
| | heard 8 x 9, peers 8 x 5, rays 16 x 3 | unchanged (`/300`, `/50`, `/10`) |
| | houses 10 x 8 -> 10 x **10** | `valid`, `dx, dy` (`sat`), `dist` (`/500`), rot sin/cos, `front_dx, front_dy`, `back_dx, back_dy` (`sat`) |
| | starts | self 0, heard 16, peers 88, houses 128, rays 228 |
| State (1144, unchanged size) | human, zombies, food, houses | all positions `/500`; `zombies.dist_to_human` = `min(d, 100) / 100` (the shaping potential's own scale) |
| | time 4 | `time` (`t / cap`), `time_left` (`(cap - t) / 1200`, replaces `bias`), `num_zombies`, `active_food` |

The actors exclude `self.x, self.y` from their input by default (a column selection in `HumanActor` / `ZombieActor`, not a layout change): absolute position would be out of distribution on every larger map, while houses already act as landmarks. The fields stay in the layout for the Python scripted bots, diagnostics and the adapter below. `train/nearest_zombie_m` must be computed from state positions (`* 500`), since `dist_to_human` now saturates at 100 m.

**What this invalidates.** Every human and zombie checkpoint (input dims change), every ONNX model in `data/models/` (the server already rejects them on `obs_dim`; move them to `data/models/legacy/` so the viewer does not list them), the policy parity fixtures (`python -m arena.export_model --parity-fixtures crates/zai-server/tests/fixtures`, since `obs_dim` changes), the Python scripted bots (they read `self.x/y` and `houses.dx * map_size`; they must read meters from the new fields, and their baselines are re-measured), and the `layout_fields_match_the_writers` test. Replays stay valid: they store actions and the dynamics do not change, which a test re-simulating an existing replay file to its stored `state_hash` must confirm.

**Cheapest new starting checkpoints: distillation through an adapter (about 1 h of GPU time instead of about 8 h).** v2 keeps enough information to rebuild v1 on maps up to about 140 m: `x/size = (x/500) * 500 / size`, house deltas = direction x far distance, `time / cap` from `time_left`, state positions rescaled and `dist_to_human` from positions. Door deltas beyond 100 m saturate; the adapter then uses the house-center distance (at most ~4 m error, and only on a 75 m map when the human is more than 100 m from a door). `zai_env.legacy.adapt_v1(obs_v2, config)` lets the old frozen actors and critics play in the v2 env, and `python -m zai_rl.distill` trains a fresh v2 actor and critic on them:
- On-policy DAgger: each env's episode is driven by the teacher with probability `beta` (1 -> 0 over the first 30% of steps), otherwise by the student. Loss: `KL(teacher || student)` over masked logits (both human heads), on 64-step BPTT chunks; critic: MSE to the teacher's normalized value on `adapt_v1(state)`, `value_rms` copied from the teacher.
- Opponents: half of the envs against the other side's teacher (through the adapter), half against the scripted bot of the other side. Counts as in the `s0_small` stage.
- Teachers: human `human-s0small-ft1/final.pt` (main starter), zombies `zombie-s0small-crowd-ft1/latest.pt` (main starter, stopped at 17 M; resuming it on v1 first would cost ~4 h for a policy the league continues anyway), plus `zombie-s0small-gpu1` (M5) and `human-s0-gpu1` (M4) as extra pool seeds (the M4 human also seeds S0).
- Budget: 10 M env steps per teacher (~10 min each at ~20 k env steps/s; only a forward pass for the teacher and a supervised backward pass for the student).
- Acceptance per student, 512 fixed-seed episodes per count: outcome rates against the scripted bot and against the other main teacher within 3 points of the teacher's (with overlapping Wilson intervals), mean per-decision KL < 0.05.

Alternatives: train both sides from scratch inside the league (validates the league end to end but costs an unknown number of hours with a cold pool and zombies that get no signal from a starving random human, 4.6); or re-run the M4/M5/4.7 recipes on v2 (~8 h of GPU time across five runs).

#### 4.8.3 Throughput: profiling and optimizations

**What is known.** End-to-end on the P100 (1024 envs, 20 simulation threads): 25 k env steps/s for the human vs scripted zombies (5.3 s per 131 k-step iteration), 15.8 k for zombies with 2-4 agents (8.3 s per iteration, wall time including evaluation) and ~6 k with 8-10 agents (22 s). From those two zombie runs, each zombie agent costs ~2.2 ms per iteration (~17 us per agent decision, rollout inference plus update), with a fixed cost of about 1.5 s per iteration (simulation, glue code, scripted opponent). `perf/steps_per_s` excludes evaluation, replay and checkpoint time (it is measured before them), so the wall clock is 5-10% slower than logged. The raw simulation (9.2 us per decision step per core, M1) is not the bottleneck: 1024 envs on 20 cores take ~0.5-1 ms per step, ~0.1 s per 128-step rollout.

**M6.0 profiling (GPU server, about 1 h, no behavior change).**
1. Read `perf/rollout_s`, `perf/update_s` and the wall time between metric points of `human-s0-gpu1`, `zombie-s0small-gpu1` and `zombie-s0small-crowd-ft1` from the metrics database (`GET /api/metrics?run_id=<id>&keys=perf/rollout_s,perf/update_s,perf/steps_per_s`). The wall-time gaps give the evaluation overhead.
2. Add finer timers, logged as `perf/*` by both current trainers: `sim_s` (time inside `VecEnv.step`), `opponent_s` (bot or frozen policy `act`), `policy_s` (learner forward including host-to-device and device-to-host copies, with `torch.cuda.synchronize()` around it on profiling runs only), `glue_s` (rest of the rollout: `np.concatenate`, `.copy()`, list appends), `update_s` split into `update_gather_s` (state gather) and `update_step_s`, plus `eval_s`, `replay_s` and `checkpoint_s`.
3. One `torch.profiler` trace of a single iteration per trainer (`record_function` ranges for the phases above), plus `nvidia-smi dmon -s u` and per-core CPU utilization sampled across one iteration. The expected pattern: 20 cores idle during the update and the GPU idle during the rollout.
4. Write the result to `docs/reports/throughput_profile.md` and replace the budget estimates below with the measured ones.

**Optimizations to consider (in expected order of payoff; each is checked for equal learning curves on `s0_small` at 20 M steps):**
1. **Factorized zombie critic first layer.** `W1 [s; o] = W_s s + W_o o`: compute `W_s s` once per (t, env), `[T, E, 512]`, and gather it per agent, instead of gathering `[mb, 64, 1144]` states (675 MB per minibatch at 9 zombies) and multiplying per agent. Mathematically identical (existing critic weights split into `W_s`, `W_o`); it removes ~65% of the critic's first-layer FLOPs at 6 zombies and more at higher counts.
2. **One Rust call per step for all groups.** Today each group is a separate `VecEnv` (own rayon pool) stepped one after another from Python, with per-group `np.concatenate`; M6 has 9+ groups (A/B/C x 3 counts), so each parallel loop gets ~100 envs over 20 threads and the copies grow. Add `zai_sim.VecEnv.from_groups([(config, num_envs), ...])`: one env list with per-env configs, one parallel loop, zombie obs written directly on the flat agent axis `[A, 276]` with `agent_env`, and no Python concatenation.
3. **Preallocated rollout tensors and pinned copies.** Replace the per-step lists plus `torch.stack` (a second copy of ~1.2 GB of zombie observations per iteration) with `[T, ...]` tensors filled in place; copy VecEnv buffers through a pinned staging tensor with `non_blocking=True`.
4. **Evaluation out of the training loop.** The arena (4.8.6) does the fixed-seed evaluations in its own process; the league trainer only logs training-episode outcomes and tactic counters, which come for free.
5. **Zombie update subsampling.** Use a random 50% of the zombie sequences per epoch (transitions of zombies in the same env are strongly correlated). This changes the algorithm, so it must show equal curves before adoption.
6. **CUDA graphs for the fixed-shape rollout forward passes.** Learner batch sizes are static. `torch.compile` is not an option: Triton (the inductor GPU backend) requires compute capability 7.0, and the P100 is 6.0.
7. Later, if still bound by the update: overlap the next rollout with the current update (one-iteration policy lag, corrected by the PPO ratio). Not planned for M6.

**Budget estimates for co-training on the P100** (model: 1.5 s fixed + 2.9 s human learner on 75% of the envs + 2.2 ms per learner zombie agent on 75% of the agents + 0.3 s frozen inference, per 131 k env-step iteration; "improved" assumes optimizations 1-4 cut the per-agent cost to 1.0 ms and the fixed and human parts to 1.0 s and 2.0 s):

| Stage | Mean zombies | Env steps | Current: env steps/s, time | Improved: env steps/s, time |
|---|---|---|---|---|
| `s0_small` | 6 | 200 M | ~8.9 k, ~6 h | ~16.6 k, ~3.3 h |
| S0 | 6 | 300 M | ~8.9 k, ~9.4 h | ~16.6 k, ~5 h |
| S1 | 12 | 500 M | ~5.2 k, ~27 h | ~10.5 k, ~13 h |
| S2 (M8, for reference) | 18 | 1-3 B | ~3.7 k, 3-9 days | ~7.7 k, 1.5-4.5 days |

M6 in total (three stages) is about 42 h at the current throughput and about 22 h improved, plus ~10% for the arena and about 1 h per exploitability probe. Optimizations 1-4 are therefore recommended before S1; S2 (M8) is not practical without them.

**Measured in M6.0 (2026-11-27, `docs/reports/throughput_profile.md`).** The trainers are GPU-bound (simulation 8-11% of an iteration, CPU user time 12-14%, GPU 46-73% busy). The largest single cost was not in the list above: `run_gru_segments` ran the GRU once per time step at which any row of a minibatch restarted an episode, which in large minibatches is nearly every step. Running every episode segment as its own zero-padded row (exact, tested against the old implementation) cut the 8-10 zombie update from 9.5 s to 6.8 s (7.6 k -> 8.8 k env steps/s) and makes the update cost independent of episode length. Measured cost model per iteration: 1.8 s fixed, 2.8 s for the human learner, 1.21 ms per learner zombie agent and ~0.5 s of frozen inference, which gives ~12.2 k env steps/s on `s0_small`/S0 (6 zombies), ~8.1 k on S1 and ~6.0 k on S2, so about 28 h for the three M6 stages instead of 42 h. Remaining order of payoff: factorized critic first layer (~1-1.5 s per crowd iteration), evaluation in the arena (6-10%), opponent inference batched per slot (16% in the crowd run), one Rust call for all groups with preallocated buffers (13-17%), CUDA graphs. The trainer service sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, without which the crowd run fragmented GPU memory and failed with ~10 GB available (another container held 5.5 GB).

#### 4.8.4 `MatchTrainingEnv` and the league trainer

**Status (2026-11-27): implemented** in `zai_rl/train_league.py` (`League`, `LeagueConfig`, `Guard`), `zai_rl/league/pool.py`, `zai_rl/league/slots.py` and `envs.MatchTrainingEnv` / `league_groups`, configs `configs/train/league_cpu.yaml` and `league_s0small_gpu.yaml`, `make train-league{,-gpu}`. Differences from the text below: `HumanTrainingEnv` / `ZombieTrainingEnv` stay as they are (no wrappers); the learners' `collect` was split into `HumanRollout` / `ZombieRollout` (`begin/act/record/finish`, bit-identical rollouts) and the league drives both through them; curriculum gates and stage advance (M6.5) are not in yet, and the trainer runs a light anchor evaluation against the scripted bots (`anchor/*`, every `eval_every` iterations) until the arena takes over.

**Environment.** `envs.MatchTrainingEnv(config, groups, pool_sides, seed, num_threads)` with `groups` a list of `GroupSpec(kind in {A, B, C}, zombie_count, num_envs)`. Defaults: A 50%, B 25%, C 25% of `num_envs`, each split equally across the stage's zombie counts (`group_sizes`), so 9 groups. Env axis `[E]` ordered by kind, then count. Static index arrays built once:
- `human_env [E_h]`: envs of A and B (human learner rows); `zombie_env [E_z]`: envs of A and C; `agent_env [A_z]`: for each learner zombie, its row in `zombie_env` (zombie `n` of env `e`, as in M5), so the MAPPO buffers stay `[T, A_z, ...]` with state stored per env `[T, E_z, 1144]`.
- Opponent rows: zombies of group B envs (`[A_B]`) and humans of group C envs (`[E_C]`), each with a per-env `slot [E]` index (below).
- `step(human_actions [E_h, 2], zombie_actions [A_z]) -> MatchStep` holding `human: HumanStep` (rows `E_h`), `zombie: ZombieStep` (rows `A_z`, `final_obs`, `final_state`), and `episodes`: one record per finished env with `(env, kind, zombie_count, opponent_id, outcome, length, stats)`, where `stats` is the Rust tactic-counter row (4.8.6).
- `HumanTrainingEnv` and `ZombieTrainingEnv` become thin wrappers (all envs of kind B or C, with the opponent factory as a single pinned slot), so `train.py` and `train_zombie.py` keep working unchanged. A test checks that the wrappers produce the same trajectories as the current classes for the same seeds.

**Frozen opponents batched per slot.** Each opponent side has `K = 4` resident slots (configurable): each slot holds one pool entry, a frozen actor on the GPU or a scripted bot. Every opponent row carries its env's slot id, assigned at episode start. Per step, for each resident actor slot `k`: `idx = (slot == k).nonzero()`, then `actor_k.step(obs[idx], h[idx])`, scattered back; that is at most 4 small forward passes per side (stacking the slot weights with `torch.func.stack_module_state` + `vmap` is a later option if profiling shows it matters). Hidden states live in one `[rows, H]` tensor per side (one hidden size per side within a league, checked on load) and are cleared at episode end. Scripted slots: one bot instance per VecEnv group acts on all envs of the group each step and only the rows assigned to the slot are used (the bots are vectorized numpy and keep per-env waypoints, which reset harmlessly). **Leases:** every `lease_iters = 5` iterations, the oldest non-scripted slot starts draining: no new episodes are assigned to it, and when its last episode ends it is reloaded with a new PFSP sample from the pool (4.8.5). On S0, a slot drains in at most 600 decisions (about 5 iterations). An opponent therefore never changes within an episode, so win-rate bookkeeping and hidden states stay consistent. Episode start: a slot is drawn with probability proportional to the PFSP weight of its entry among the non-draining slots. Slot 0 of each side is pinned to the scripted bot with a fixed 20% share of the B/C episodes (scripted bots are always in the pool; this also keeps the anchors of the gates trained against).

**Co-training loop (`zai_rl.train_league`, one process, one GPU).** `HumanPPO.collect` and `ZombieMAPPO.collect` are split into `begin(T)`, `act(batch) -> (actions, aux)`, `record(step, aux)` and `finish(next_batch) -> rollout` (GAE, truncation bootstrap) over preallocated buffers. The existing `collect` methods become a loop over these four calls (same results, checked by test). Per iteration: 128 x (`human.act`, `zombie.act`, opponent slots act, `env.step`, both `record`), then `finish` and `update` for both learners sequentially on the GPU, then league bookkeeping (pool statistics, leases, guard, snapshots). Iteration size at E = 1024: human 768 x 128 = 98 k transitions, zombies 0.75 x 1024 x mean count x 128 (590 k at 6 zombies). `update()` gains `epochs` and `lr_scale` overrides for the imbalance guard. `total_steps` counts env steps over all groups; each learner logs its own transition count.

**Checkpoint layout.** Learner checkpoints stay where the existing tools look for them, and league state is separate:

```
/checkpoints/human/<run_id>/{latest.pt, itNNNNNN.pt}    # HumanPPO.state_dict + extra (as today, + obs_version, stage)
/checkpoints/zombie/<run_id>/{latest.pt, itNNNNNN.pt}   # ZombieMAPPO.state_dict + extra
/checkpoints/league/<run_id>/
  league.pt              # iteration, steps, stage index, pool statistics, slot leases, guard state, RNG states
  pool.json              # snapshot index (also read by the arena)
  pool/human/h0007.pt    # actor only: {actor, hidden, obs_version, side, steps, stage, source}  (~2.8 MB)
  pool/zombie/z0007.pt   # (~0.7 MB)
  crossplay.jsonl        # arena results, append-only
<ZAI_DATA_DIR>/leagues/<run_id>/{pool.json, arena.json}   # copies for the viewer (4.8.6)
```

`--resume /checkpoints/league/<run_id>/league.pt` restores both learners from their `latest.pt`. Exported ONNX models need distinct ids because both sides share the run id: `<run_id>-human` and `<run_id>-zombie` (`export_training_model` currently uses `run_id`, so the two would overwrite each other). Training replays (`record_training_replays`, `match_id = run_id`) play the latest human against the latest zombies.

#### 4.8.5 Snapshot pool and PFSP

- **Entries:** `{id, side, path, steps, stage, source: league | distilled | scripted | random, protected, created}`. Scripted bots are entries without a path. Random bots are Elo-only (floor), never sampled for training.
- **Snapshots:** each learner's actor every `snapshot_every_steps` (20 M on S0/S1, 10 M on `s0_small`; at ~9 k env steps/s that is one every 20-35 min), and always at a stage end. Seed entries per stage: the scripted bot, the stage starter, and the previous stage's final snapshot (on `s0_small`, the four distilled teachers).
- **Eviction:** cap of 50 per side; protected entries are scripted bots, seeds, stage finals and every 10th snapshot; when over the cap, the oldest unprotected entry is evicted (its file is kept on disk, but it no longer appears in `pool.json` for sampling).
- **Win-rate bookkeeping** (trainer side, from group B/C training episodes): score 1 for a learner win, 0.5 for a starvation draw, 0 for a loss (same scoring as Elo, section 7 #16). Each `(learner side, entry)` pair holds decayed sums `n <- 0.98 n + games`, `w <- 0.98 w + score` per iteration, and the estimate is `p = (w + 1) / (n + 2)` (prior 0.5). This measures the current stochastic learner against the entry under training conditions; Elo (4.8.6) is the fixed-seed measurement.
- **PFSP weight** when a lease is renewed: `f(p) = (1 - p)^2` ("hard" PFSP, AlphaStar), mixed with 10% uniform over the stage's entries. Section 4.3's `p (1 - p)` gives zero weight to entries the learner never beats, which is exactly the forgetting case the pool is meant to catch; it stays available as `pfsp: variance` for ablation.
- **Imbalance guard** (4.3, made concrete): every 10 iterations compute `s_z` over group A episodes. If `s_z > 0.85` for 3 consecutive windows, the human gets +1 update epoch and the zombies' lr is multiplied by 0.5; symmetric if `s_z < 0.15`. The guard is released when `s_z` returns to [0.3, 0.7]. It is logged as `league/guard` (-1, 0, +1). Thresholds as configured in the league configs, and `guard_mode: freeze` (skip the winning side's update) since short2: 4.8.9. If more than 50% of group A episodes end in starvation for 3 windows, the trainer logs `league/starvation_alarm`, because zombies get no reward for starvation (section 3.8) and the league is drifting towards risk 2 of section 8.

#### 4.8.6 Arena: Elo, exploitability probe, tactic metrics

**Status (2026-11-27): implemented**: `arena/elo.py` (Newton-fitted Bradley-Terry with the single anchor and a Gaussian prior, binomial bootstrap), `arena/league.py` (`Arena`: Elo set, cross-play into `crossplay.jsonl`, `arena.json`, `arena` metrics), `arena/probe.py` (fine-tunes with the single-side trainers in a subprocess, gaps into `probes.jsonl` and `probe/<side>_gap`), the server's `GET /api/leagues{,/{id}}` (`leagues.rs`) and the viewer's League tab (`web/src/screens/league.ts`: gate checklist, Elo ladder, cross-play heatmap, tactics table, pool tables with PFSP weight and learner score); `make arena-gpu`, `make probe-gpu`. Not yet: probe checkpoints entering the pool as exploiters (the pool belongs to the trainer process), and the gate checklist (M6.5).

**Process.** `python -m arena.league --run-id <id>` runs as a second process in the trainer container (`make arena-gpu`), on the same GPU (small batches) with 3 simulation threads (the league trainer drops to 17). It watches `pool.json`, plays each new snapshot against the **Elo set** of the other side (the last 10 snapshots of the stage, scripted, random, the stage's references) with `arena.matches.play` extended to return per-episode outcomes and tactic rows. That is 128 episodes per training zombie count on fixed seeds per matchup; results are appended to `crossplay.jsonl` and never recomputed. Cost: a new human/zombie snapshot pair needs ~26 matchups, about 2-4 min on S0, so the arena stays idle most of the time between snapshots.

**Elo.** Bradley-Terry maximum likelihood on episode scores (win 1, starvation 0.5, loss 0), on the Elo scale (`400 log10`), fitted over the whole stage table at each update (order-independent, unlike sequential Elo updates), with a weak Gaussian prior (sigma 400) for entries with few games. Cross-play is bipartite (humans only play zombies), so the ratings have a single free offset: **one anchor**, the scripted zombies at 1000. The scripted human's rating is then a measured number (it reflects game balance as much as skill). This refines section 4.5, which anchored both scripted bots at 1000, and that is over-determined. 95% intervals come from 200 bootstrap resamples over episodes. Elo assumes transitivity, so the viewer also shows the raw cross-play matrix, where cycles are visible.

**Exploitability probe.** Run at every gate check and every 200 M env steps. For each side, start from the learner's own latest checkpoint (`init_checkpoint`), fine-tune against the frozen latest opponent for 10 M env steps with the existing single-side trainers (`opponent: policy`, lr 1e-4, configs `configs/train/probe_{human,zombie}.yaml`), then compare: gap = probe score - learner score against that opponent, on the arena's fixed seeds. A from-scratch best response is not feasible at this budget (M4 needed 18 M steps just to beat the scripted baseline). Cost: ~15-25 min per side. During a probe the league trainer runs with 10 simulation threads (or pauses at gates). The probe's final checkpoints go into the pool as protected `source: probe` entries (exploiters, as in AlphaStar).

**Tactic metrics (subset of 4.5).** Status (2026-11-27): the P1 counters are implemented (`crates/zai-sim/src/stats.rs`, `STATS_LAYOUT` with 15 values, `VecEnv` `info["final_stats"]`, `Env.episode_stats()`, one rule test each in `src/tests/stats.rs`) and aggregated by `arena.tactics.tactic_metrics` from `arena.matches.play_detailed`; P2 and the arena/viewer wiring are still to do. A risky pickup is one heard by a zombie (within `min(pickup radius, hearing radius)`), and catch geometry is measured at the catching tick. Counters are accumulated in Rust during `Env::step`, so they are free for every training episode and identical in the server. They live in a new `crates/zai-sim/src/stats.rs`: `EpisodeStats`, exported with a `STATS_LAYOUT` table like the obs layouts, `Env::episode_stats()`, and `VecEnv` `final_stats [E, K]` (rows valid where an episode ended, K ~ 24). Python aggregates them (means, percentiles, Wilson or bootstrap intervals). Each counter gets a Rust rule test on an arranged state.

| Priority | Side | Metric | Where |
|---|---|---|---|
| P1 | Human | Survival time p10 / median / p90, by cause | Python (outcome, length) |
| P1 | Human | Food: packages picked, eaten from inventory, mean carried, fraction of time with `carried >= 3` | Rust |
| P1 | Human | Noise: events per minute by type; risky pickups (a zombie within 100 m, i.e. one hears it) per episode | Rust |
| P1 | Human | Doors: closes per episode; defensive closes (a zombie within 30 m of the door at close time) | Rust |
| P1 | Human | Fraction of time inside houses | Rust |
| P1 | Zombies | Catch rate and time to catch per count (exists) | Python |
| P1 | Zombies | Encirclement at catch: maximum angular gap of the zombies within 50 m of the human at the catching tick (mean), and the fraction of catches with gap < 120 degrees | Rust |
| P1 | Zombies | Flanking at catch: distinct 8-sectors of the 3 nearest zombies at the catching tick | Rust |
| P1 | Zombies | Search dispersion: mean pairwise distance over decisions in which no zombie heard anything in the last 30 s | Rust |
| P2 | Human | Escapes through the opposite door within 20 s of a close; zombie distance when entering a house | Rust |
| P2 | Zombies | Noise response (fraction of hearers that close >= 5 m on the source within 10 s, i.e. responders vs sentinels); door coverage; flanking over the 30 s before a catch (ring buffer) | Rust |

Baselines for every metric: scripted vs scripted and random, measured at stage start (`tactics/baseline_*`).

**How results reach the viewer.**
- Scalars: the trainer posts under `run_id` with models `human` and `zombie` (two `MetricsLogger`s); the arena posts with model `arena` (already accepted by `metrics.rs`) under the same `run_id`, at the snapshot's env step, so one run in the viewer shows all three. No schema change in `metrics.rs`.
- Tables that are not time series (snapshot list with Elo and intervals, cross-play matrix, PFSP weights, gate checklist, stage history): `pool.json` (trainer) and `arena.json` (arena) under `<ZAI_DATA_DIR>/leagues/<run_id>/`, served merged by a new `GET /api/leagues` and `GET /api/leagues/{id}` in `api.rs`, mirrored in `web/src/types.ts`.
- Web: `web/src/curves/grouping.ts` puts `/gate/`, `/anchor/`, `/elo/` and `/tactics/` at the front of `ORDER`; the key conventions below reuse the existing `baseline_`, `_lo` / `_hi` and `_zN` grouping. The League tab of a run (`web/src/screens/league.ts`, present when `/api/leagues/{id}` exists for the run) draws the cross-play heatmap (human snapshots x zombie snapshots, cell = human score), the snapshot table, the PFSP weights and the gate checklist.

**Metric keys** (new; the existing `train/*`, `episode/*` and `perf/*` stay):

| Model | Keys |
|---|---|
| `human`, `zombie` (trainer) | `episode_A/{caught,starved,survived}`, `league/{stage,guard,starvation_alarm}`, `pool/{size,pfsp_entropy,score_min,score_mean}`, `tactics_train/<metric>`, `perf/{sim_s,opponent_s,policy_s,glue_s,update_gather_s,update_step_s}` |
| `arena` | `elo/human`, `elo/zombie` (+ `_lo`, `_hi`), `elo/baseline_human` (scripted human, drawn on the `elo/human` chart), `anchor/survived` and `anchor/caught` (+ `baseline_`, `_lo`, `_hi`, `_zN`), `xplay/{human,zombie}_score_vs_old`, `probe/{human,zombie}_gap`, `gate/<condition>` (margin to the threshold, > 0 passes) and `gate/passed`, `tactics/<metric>` (+ `baseline_`, `_lo`, `_hi`) |

#### 4.8.7 Reuse and new code

| Piece | Existing code | M6 action |
|---|---|---|
| Env groups, fixed opponents | `envs.HumanTrainingEnv`, `envs.ZombieTrainingEnv`, `group_sizes` | New `MatchTrainingEnv` (4.8.4); the two classes become wrappers, with a trajectory-equality test. |
| Rollout loops | `HumanPPO.collect`, `ZombieMAPPO.collect` | Split into `begin/act/record/finish` over preallocated buffers; `collect` kept as a loop over them (equality test). |
| Updates | `HumanPPO.update`, `ZombieMAPPO.update` | Unchanged except `epochs` / `lr_scale` overrides; `ZombieCritic` gets the factorized first layer (weight-compatible). |
| GAE, BPTT, `RunningMeanStd`, `save_checkpoint` | `algos/common.py` | Reused; `save_checkpoint` adds `obs_version`. |
| Frozen policies | `policy.RecurrentHumanPolicy`, `RecurrentZombiePolicy` (`from_checkpoint`) | Reused for loading; new `league/slots.py` (`OpponentSlots`: resident slots, row indices, hidden states, leases). |
| Config loading | `TrainConfig.load`, `ZombieTrainConfig.load` | New `LeagueConfig` (`human: PPOConfig`, `zombie: MAPPOConfig`, `league:`, `stages:`), same unknown-key check; configs `configs/train/league_{cpu,gpu}.yaml`. |
| Entrypoint | `train.py`, `train_zombie.py` | New `zai_rl/train_league.py`; Makefile `train-league`, `train-league-gpu`, `arena-gpu`, `distill-gpu`. |
| Wilson, per-count catch rates | `train_zombie.wilson`, `catch_rates` | Move to `arena/stats.py`, shared by the trainers and the arena. |
| Batched matches | `arena.matches.play` | Add `play_detailed` returning per-episode outcome, length and tactic rows; `MatchStats` unchanged. |
| Pool, Elo, scheduler | (planned in section 2 as `league/{pool,elo,scheduler}.py`) | New: `league/pool.py` (index, eviction, decayed scores, PFSP), `league/elo.py` (Bradley-Terry fit, bootstrap), `league/scheduler.py` (group layout, guard, gates, stage advance). |
| Arena | `arena/` (balance sweep, export) | New `arena/league.py` (watcher, cross-play, Elo, `arena.json`, metrics) and `arena/probe.py` (launches the single-side trainers). |
| Metrics | `MetricsLogger` | Reused (two trainer instances plus one arena instance). |
| Model export, replays | `export_training_model`, `record_training_replays` | Reused; ids `<run_id>-human` / `<run_id>-zombie`; metadata gains `obs_version`. |
| Observation encoders | `obs.rs` | Layout v2 (4.8.2), `OBS_VERSION`; `layout_tests` updated. |
| Tactic counters | none | New `stats.rs` (`EpisodeStats`, `STATS_LAYOUT`), `VecEnv.final_stats`, `zai_env.layout.STATS`. |
| Vector env | `zai-py` `VecEnv` | `final_stats`; `VecEnv.from_groups` (one call for all groups) after M6.0 confirms the gain. |
| Legacy adapter, distillation | none | New `zai_env/legacy.py` (`adapt_v1`), `zai_rl/distill.py`. |
| Server | `policy.rs` (`obs_dim` check), `api.rs`, `metrics.rs` | `obs_version` check; `GET /api/leagues{,/{id}}`; `metrics.rs` unchanged. |
| Viewer | `curves/grouping.ts`, `types.ts` | `ORDER` entries; new `screens/league.ts`; types mirrored. |
| Python bots | `bots/scripted_{human,zombie}.py` | Read meters from the v2 fields (absolute `x, y` now `/500`); a test checks that they choose the same actions as v1 on the same states (through the adapter). |

#### 4.8.8 Acceptance criteria for M6

1. **Layout v2 and starters:** all Rust and Python tests pass; parity fixtures are regenerated and `tests/policy_parity.rs` passes; an existing replay re-simulates to its stored `state_hash`; each distilled starter meets 4.8.2 (outcomes within 3 points of its teacher, KL < 0.05).
2. **Profiling:** `docs/reports/throughput_profile.md` with the per-phase split of the three reference runs and of a league iteration; the budget table above updated with measured numbers.
3. **League mechanics:** one `train_league` process trains both sides with groups A/B/C, slot leases, PFSP and the guard, and resumes from `league.pt` with identical pool state.
4. **Curriculum:** the league passes `G(s0_small)` and `G(S0)` (4.8.1) within their maximum budgets and advances automatically.
5. **Elo improvement against fixed anchors (the row-9 criterion, made measurable):** on S1, the latest snapshot of each side is at least +100 Elo above its S1 starter, with non-overlapping bootstrap intervals, and both anchor conditions of the S0 -> S1 gate hold on S1. Passing `G(S1)` is reported but not required; S1 continues in M8 if needed.
6. **No cycling:** at the end of each stage, `xplay/*_score_vs_old` >= 0.55 for both sides and the probe gap <= 20 points.
7. **Tactics:** on the last stage reached, at least two P1 tactic metrics per side differ from the scripted baseline in the intended direction with non-overlapping 95% intervals (for example: more defensive closes and fewer risky pickups for the human; more encirclement at catch and higher search dispersion for the zombies).
8. **Viewer:** the run page shows the Elo curves with intervals, anchors, gates, tactic charts with baselines, the cross-play heatmap and the snapshot table, live while the league runs.

Note (2026-12-02): the project-level definition of done is section 4.10, measured on S1 (the verdict map); S2 is no longer its target. Criteria 4-7 above predate it: the gates of criterion 4 follow 4.10.3, and whether criteria 5-7 stay as written for closing M6 or are replaced by the checklist of 4.10.2 is open.

#### 4.8.9 Staged rollout and de-risking before GPU runs

1. **Before touching `obs.rs`** (CPU, minutes): dump v1 observations, states and actions for 3 episodes per stage config from the current build into `python/tests/fixtures/obs_v1.npz`. After v2 lands, re-simulate the same seeds and actions and check `adapt_v1(v2) == v1` (atol 1e-5 on `s0_small`; door deltas beyond 100 m excepted on S0). This is the only cheap way to prove that the teachers see their own input distribution.
2. **CPU tests (pilot, minutes):** layout v2 tests; wrapper trajectory equality; `act/record/finish` equals `collect`; `MatchTrainingEnv` index round-trips (human rows, flat agents, opponent rows); slot draining never switches an opponent inside an episode; PFSP sampling frequencies match the weights (chi-square); the Elo fit recovers ratings on synthetic Bradley-Terry data within 30 points; decayed score bookkeeping; one Rust rule test per tactic counter; guard state machine; `league.pt` resume round-trip.
3. **CPU pilot run (Apple Silicon, ~30 min):** `league_cpu.yaml`, 128 envs, `s0_small`, 2 M env steps, pool seeded only with scripted bots and snapshots every 0.5 M steps; the arena running alongside. Go if nothing crashes, the pool grows, leases rotate, `arena.json` fills in and the viewer panels render.
4. **GPU profiling (M6.0, ~1 h):** as in 4.8.3, on the current code. Implement the optimizations chosen (decision 5 below) and re-measure before M6.5.
5. **GPU distillation (M6.1, ~1 h):** four teachers, acceptance as in 4.8.2.
6. **Short GPU league (~1-2 h, 30-50 M env steps on `s0_small`):** go if both critics' explained variance > 0.2, `s_z` stays within [0.1, 0.9], PFSP weights are not uniform after 20 M steps, the arena lags by at most one snapshot, throughput is within 20% of the estimate, and neither side's anchor score drops more than 10 points below its starter.
7. **Full run (M6.5, ~1-2 days):** `s0_small` -> S0 -> S1 with gates and probes; stop at any gate that fails at its maximum budget.

**Results so far (2026-11-28).**
- Distillation (step 5): the transplanted starts (`zai_rl.transplant`) were accepted with margin: `human-s0small-distill` (from `human-s0small-ft1`) max gap 2.0 pts, KL 0.0014; `zombie-s0small-crowd-distill` 0.7 pts, KL 0.0000; `zombie-s0small-m5-distill` 0.3 pts, KL 0.0010; `human-s0-m4-distill` (on S0, where the map exceeds 100 m and the rewrite is approximate) 1.4 pts, KL 0.0048. 10 M env steps each, 10-27 min. A cold student of the first teacher had plateaued at a KL of ~0.7.
- CPU pilot (step 3, `league-cpu-pilot1`, 2 M steps from scratch, 128 envs, ~740 env steps/s on the GPU server's CPU): no failures; 4 snapshots per side, every entry played (51-581 games), leases rotated on both sides, PFSP weighted the entries the learner scores worst against highest, the starvation alarm fired as expected for learners from scratch.
- Short GPU league (step 6, `league-s0small-short1`, `league_s0small_gpu.yaml`, 40 M env steps in 1 h 40 min with the arena alongside). Met: critics' explained variance 0.72-0.83, group A `s_z` inside [0.1, 0.9], PFSP entropy 0.78-0.89 (uniform would be 1.39), the arena at most one snapshot behind, anchors stable (human vs scripted zombies 89-92% survived, zombies vs scripted human 75-80% caught, against scripted baselines of 57% and 20%). Elo: the human rose from its starter's 1439 to 1683 at 30 M (`h0003`), the zombies stayed flat (starter 1441, snapshots 1426 / 1400 / 1424). **Not met:** throughput 7.3 k env steps/s against the 12.2 k of the model (per iteration: opponents 5.0 s, glue 3.5 s, learner forward 3.1 s, simulation 1.0 s, update 5.4 s, evaluations ~1.4 s amortized), i.e. the cost of the 9 groups and the frozen opponents, which optimizations 2-4 of 4.8.3 target. **Finding:** the zombie learner barely moves (`approx_kl` ~0.001 or less throughout, entropy flat at 1.9-2.0, lr 1.5e-4 decaying to 0 over the run) while the human improves, so group A drifts to the human (`s_z` 0.59 -> 0.15, survival 40% -> 85%) and the guard, which needs `s_z < 0.15` for 3 windows, never engaged. Tactics that moved: defensive door closes 0.14 -> 0.24 per episode, time to catch 135 -> 166 s, encircled catches 6.6% -> 10%; `risky_pickup_fraction` is always 1.0 on the 75 m map (every pickup is within 100 m of a zombie), so it only becomes informative from S0.
- Follow-up to the short league (2026-11-27). Zombie learner: lr 1.5e-4 -> 3e-4 and 3 -> 4 epochs; imbalance guard thresholds 0.3 / 0.7 for 2 windows, released in [0.35, 0.65] (`league` section of both league configs). Throughput: CUDA graphs of the actors' decision step for the learners and the resident opponents, one device-to-host transfer per decision, contiguous learner rows (groups ordered B, A, C): 7.0 k -> 10.8 k env steps/s on `s0_small` (details in `docs/reports/throughput_profile.md`); the single Rust call for all groups was dropped because simulation is only 8% of an iteration. Second short league: `league-s0small-short2`.
- Second short GPU league (step 6, `league-s0small-short2`, 2026-11-27/28, `league_s0small_gpu.yaml` with the follow-up above, 40.1 M env steps, interrupted once and resumed from the iteration-220 checkpoint; full report `docs/reports/league_s0small_short2_status.md`). The zombie learner now updates (entropy 1.94 -> 1.37, `approx_kl` 0.005 -> 0.001) and learns to hunt (vs the scripted human: caught 0.77 -> 0.83, scripted baseline 0.20), but not against the learned human. Group A `s_z` 0.63 -> 0.23 (14.4 M) -> 0.13 (36.7 M); the guard sat at -1 from ~7.9 M steps to the end and `s_z` kept falling. Elo (scripted zombies 1000): human starter 1453 -> h0001 1588 / h0002 1657 / h0003 1660 (plateau); zombie starter 1425, snapshots 1368 / 1398 / 1393, none above the starter; h0003 survives z0003 85% of the time. Both learning rates were near 0 for the last ~10 M steps (zombie 3e-4 -> 2.3e-5, human 1e-4 -> 3.8e-6), because `progress = steps / max_steps` and `max_steps = total_steps` without a curriculum. Tactics: encircled catches ~7.5% and ~2.5 catch sectors, flat over the run; the human survives by running (inside a house < 1% of the time, 0.24 door closes per episode). Explained variance ~0.76. Throughput ~9.7 k env steps/s vs 12.2 k of the model (-20%, borderline). No snapshot after 30.3 M (the budget end does not snapshot, and the arena was stopped before the end). **Verdict: no-go for M6.5**: `s_z` stayed inside [0.1, 0.9] only barely (0.13 and falling with the guard engaged), and the zombie side does not improve in Elo. Changes below, validated by `league-s0small-short3`.

**Changes for `league-s0small-short3` (approved 2026-11-28).** All three are off by default, so existing configs and runs are unchanged. Run: `configs/train/league_s0small_short3_gpu.yaml` (= `league_s0small_gpu.yaml` plus the values below, `env_config: configs/env/s0_small_surround.yaml`, which is `s0_small.yaml` plus the two reward keys; the stage spec has no reward overrides, and editing `s0_small.yaml` would change the distill/M5/4.7 configs), `--total-steps 40000000`, arena alongside until the final snapshot is rated.

1. **Learning-rate floor.** `PPOConfig.lr_floor` / `MAPPOConfig.lr_floor` (fraction of `lr`, in [0, 1], default 0): `lr = cfg.lr * lr_scale * max(lr_floor, 1 - progress)`. The entropy schedule is unchanged. short3: zombie `lr_floor: 0.5` (lr never below 1.5e-4, i.e. 4x the mean zombie lr of short2's last 10 M steps; at 3e-4 `approx_kl` was 0.005, well under the usual 0.01-0.02, so the higher late lr is not a stability concern). Human stays at 0: it is the leading side, and a decaying human is a slower-moving target. In M6.5 the floor only bites past 50% of a stage's `max_steps` (150 M on `s0_small`), so it matters most for short runs and long stages; revisit for the human if a gate finds it lagging.
2. **Freezing guard.** `league.guard_mode: scale | freeze` (default `scale` = current behavior). `freeze` extends the overrides: while `state = -1` the human's update is skipped (no GAE, no optimizer step, no `value_rms` update; it still acts in A/B rows), symmetric for `state = +1`; the losing side keeps its +1 epoch; `lr_scale` 0.5 is not used in this mode. Skipping rather than `lr_scale = 0` keeps Adam's moments untouched and saves the ~2.8 s human update per iteration, which also helps the throughput criterion. A frozen side is not snapshotted again until it has updated since its last snapshot (no duplicate pool entries). This turns the guard into alternating training while the league is unbalanced; the existing release band [0.35, 0.65] gives the hysteresis. Thresholds unchanged (0.3 / 0.7, 2 windows). Logs: `league/frozen_human`, `league/frozen_zombie` (0/1 per iteration), `league/frozen_frac_{human,zombie}` (fraction of the stage's iterations), and `train/updated` (0/1) on each side, so the gaps in the frozen side's `train/*` curves are explained. Also fix: snapshot both learners when the stage budget ends (4.8.5 says "always at a stage end"; short2 did not).
3. **Surround potential for the zombies** (Rust, `RewardConfig`): `zombie_surround_shaping` (`k`, default 0 = off) and `zombie_surround_range_m` (`R`, default 30). Team potential, added to every zombie's `Phi_i` in `zombie_potentials`, so the reward formula `r_i = team + gamma * Phi_i' - Phi_i` and the terminal convention stay as they are (`k` on a catch, 0 on starvation, bootstrap on truncation):
   `w_i = 1 - min(d_i, R) / R`, `u_i` = unit vector from the human to zombie `i`, `W = sum w_i`, `Psi = k * (W - |sum w_i u_i|) / max(W, 2)`.
   `Psi` is in [0, k]; 0 with one zombie or all zombies on one bearing; `k` for two opposite zombies at contact or any balanced ring at contact (two opposite at 10 m with R 30: `2k/3`). It is continuous in all positions (no jump when a zombie crosses `R`, unlike a gap-below-threshold indicator) and needs no sort: O(N) with one sqrt per zombie, computed at the two points where `zombie_potentials` already runs, summed in zombie order (deterministic). Walls are ignored. Potential-based, so the optimal policy is unchanged and holding a ring without closing pays `(gamma - 1) * Psi < 0` per decision (no orbiting exploit); it rewards splitting bearings while closing in, which a 0.7 m/s team needs against a 1 m/s human. A non-potential catch bonus scaled by encirclement was rejected: it changes the objective (and would have to be removed for S2 anyway) and only pays at the catch, which is the sparse event the learner already fails to reach against the learned human. short3: `k = 0.25` (half the per-zombie distance potential `c = 0.5`, so closing in stays the dominant gradient), `R = 30 m` (40% of the 75 m map side; with 50 m nearly every zombie always counts and the term would reward global spreading rather than a ring around the human). Note that this shaping targets the geometry measured by the encirclement counters (4.8.6), so on stages with the term on, `encircled` / `catch_sectors` are evidence that the term acts, not of emergent coordination; acceptance 7 of 4.8.8 is judged on S1 runs and against the Elo results. Tests (`src/tests/rules.rs`): `Psi = 0` with the key at 0 (existing reward tests unchanged) and with one zombie; the arranged values above (two opposite at 10 m -> `2k/3`, three at 120 degrees at 10 m -> `k`, all on one bearing -> 0); `Psi` changes by < 1e-3 when a zombie moves 0.01 m across `R`; `Psi = k` on a catch and 0 on starvation; with everyone stationary, each zombie's reward equals the distance-only reward plus `(gamma - 1) * Psi`. The VecEnv-vs-Env parity test covers `zombie_reward` with the term on.

The three changes are tested together (no budget for ablations before M6.5); attribution comes from their diagnostics: `train/approx_kl` of the zombie in the second half (floor), `league/frozen_frac_human` and the `s_z` trajectory (guard), encircled fraction and catch sectors (surround).

**Go criteria for `league-s0small-short3`** (in addition to those of step 6: explained variance > 0.2, PFSP not uniform after 20 M, arena at most one snapshot behind, neither anchor more than 10 points below its starter):
- **Zombie Elo:** the final zombie snapshot (at 40 M) is above the zombie starter with non-overlapping 95% bootstrap intervals (short2: best 1398 vs 1425).
- **Human Elo:** the final human snapshot is not below the human starter (freezing must not cost the human its gains; overlapping intervals allowed).
- **Balance:** group A `s_z` averaged over the last 10 M steps >= 0.25, and no guard window below 0.1 after 10 M.
- **Not just alternating:** `league/frozen_frac_human` <= 0.5 over the run. Above that, the league is mostly single-side zombie training, and the S0 gate's +100 human Elo would not be reachable.
- **Zombie learning rate working:** zombie `approx_kl` in [0.002, 0.03] over the last 10 M steps.
- **Throughput:** median `perf/steps_per_s` >= 9.8 k (within 20% of 12.2 k), measured over iterations in which both sides update; frozen iterations are reported separately because they are faster.
- Reported, not required: encircled fraction and catch sectors vs short2 (0.075, 2.5), time to catch, door use.

On no-go, the user decides at that point; the next candidates are a larger zombie share of the envs (group C 0.25 -> 0.4) and more zombie epochs, not further reward terms. (Revised after short3, below: both candidates would push harder in the direction the diagnosis identifies as the problem.)

- Third short GPU league (step 6, `league-s0small-short3`, 2026-11-28, `league_s0small_short3_gpu.yaml`, env `s0_small_surround.yaml`, 40.1 M env steps in 70 min, no errors). Elo (scripted zombies 1000): human starter 1487, h0001 1611, h0002 1612 (no h0003: the human was frozen); zombie starter 1458, z0001 1419, z0002 1429, z0003 1403, z0004 1415 (final, 40 M); bots: zombie-m5 1328, human-m4 1085, scripted human 1073. Group A per 25 iterations (`s_z`): 0.53 (3.3 M), 0.35 (6.6 M), 0.30 (9.8 M), 0.24 (13.1 M), then 0.24-0.29 to the end; the guard engaged at ~10.5 M and stayed at -1 (human frozen) to 40 M, `league/frozen_frac_human` 0.74; `s_z` over the last 10 M 0.237 (minimum after 10 M 0.215). Zombie learner: lr 3e-4 -> 1.5e-4 (floor reached), `approx_kl` over the last 10 M min 0.0018 / median 0.0022 / max 0.0028, entropy 1.94 -> 1.22, explained variance ~0.76 (human 0.83). Anchors: zombies vs scripted human caught 0.77 -> 0.83 (baseline 0.20), human vs scripted zombies survived 0.92 -> 0.89 (baseline 0.57). Tactics: encircled catches 5.4% -> 10.0% (short2 ~7.5% flat), catch sectors 2.39 -> 2.47 (flat). PFSP entropy 1.16 (zombie) / 1.48 (human). Throughput: median 10.6 k env steps/s over iterations in which both sides update (11.2 k overall).

  | Go criterion | Result | |
  |---|---|---|
  | Zombie Elo: final above the starter, intervals not overlapping | 1415 vs 1458 | fail |
  | Human Elo: final not below the starter | 1612 vs 1487 | pass |
  | Balance: `s_z` last 10 M >= 0.25; no window < 0.1 after 10 M | 0.237; min 0.215 | fail; pass |
  | Not just alternating: `frozen_frac_human` <= 0.5 | 0.74 | fail |
  | Zombie `approx_kl` in [0.002, 0.03] over the last 10 M | min 0.0018, median 0.0022 | borderline fail |
  | Throughput >= 9.8 k (both sides updating) | 10.6 k | pass |
  | Step 6 criteria (EV, PFSP, arena lag, anchors) | EV 0.76 / 0.83, PFSP not uniform, anchors stable | pass |

  **Verdict: no-go for M6.5.** The guard and the lr floor did what they were built for (the human stopped moving, the zombie lr stayed at 1.5e-4) and exposed the actual problem: for ~30 M steps the zombie learner trained against an essentially stationary human (the frozen learner, which is h0001 ~ h0002, Elo 1611 / 1612) and did not improve against it, while it kept improving against the scripted human. The bottleneck is not the human racing ahead. Worse, the Elo-implied zombie score against h0002 went down: the starter would score `1 / (1 + 10^((1612 - 1458) / 400)) = 0.29`, z0004 scores 0.24 (consistent with the measured `s_z` of 0.237), so 30 M steps against a fixed opponent made the team ~5 points worse against that opponent. The surround term acts on its own geometry (encircled 5.4% -> 10%) without any Elo effect, as anticipated in change 3 above.

**Diagnosis: why the zombie learner does not improve against learned humans (2026-11-28).** Ranked by the evidence above and by reading `algos/mappo_zombie.py`, `train_league.py`, `league/slots.py`, `models/zombie.py`, `env.rs` (`zombie_potentials`, `surround_potential`) and `obs.rs`. Each hypothesis has a cheap diagnostic (D*, listed below the table).

| # | Hypothesis | Evidence | Diagnostic |
|---|---|---|---|
| H1 | **The sparse catch signal in the zombie batch comes mostly from weak opponents.** The zombie learner trains on A (512 envs, the target human) and C (256 envs: 20% pinned to the scripted human, the rest PFSP over the starter human, h0001/h0002 and human-m4). Rough count of catch events per second of simulated time: A ~512 x 0.22 / 265 s ~ 0.43; C scripted ~51 x 0.83 / ~80 s ~ 0.53; C pool ~205 x ~0.3 / ~250 s ~ 0.25. So ~45% of the catches, and of the large positive advantages after per-minibatch normalization, come from 7% of the envs, against an opponent that flees only within 30 m and walks to the nearest food. The gradient follows tactics that catch the scripted human. | Fits all three facts: the anchor rises (0.77 -> 0.83), Elo against learned humans falls (1458 -> 1415), and the score against the stationary training opponent falls (0.29 -> 0.24). Short1/short2 show the same pattern (anchor up, Elo flat). | D1, D2, D3a |
| H2 | **Shaping-driven pursuit and clumping.** The per-agent distance potential (`c = 0.5`, 100 m) and the surround term are privileged: they reward every zombie for closing on the human's true position, including when it has heard nothing. With GAE `lambda = 0.95` (effective horizon ~20 decisions = 10 s) and an imperfect critic, the near-term shaping dominates the advantage, which favors converging on the last heard event over spreading out to search; against a human that sees 100 m in its cone and runs at 1 m/s, convergence is visible and outrun. Potential-based shaping leaves the optimal policy unchanged, but not the policy gradient's bias at this lambda. Against the learned humans the catch rate is ~0.2-0.3, so the sparse reward alone is no longer too sparse (it was in M5 from scratch, where shaping was needed). | Entropy 1.94 -> 1.22 (the policy commits to something) with no gain against the target; the surround term moved its own metric and nothing else. Not yet measured: search dispersion over the run. | D2 (dispersion), D3a vs D3b |
| H3 | **Objective mismatch on starvation.** The zombie reward pays 0 for a starvation ending (3.8, M5), while `s_z` and Elo score it 0.5. A team that drifts from pressure/guarding (which starves the human, worth 0.5 in the metric and 0 in the reward) towards pursuit lowers `s_z` and Elo at a constant catch rate. | Unknown: the starved share of group A is not in the reported numbers. It cannot explain the anchor rise, so at most a contributor. | D2 |
| H4 | **Game or information limit at counts 3/6/9.** Zombies are 0.7 vs 1 m/s, hear walking only within 10 m, and get a position fix mainly from pickups (~3-4 per episode, heard map-wide at 100 m); peers only within 50 m. Against a good evader, catches need corners, houses or blind-side approaches, and with 3 zombies there may be almost none. The balance criterion (`s_z >= 0.25` over 3/6/9) may be near the game's ceiling for this count mix. | Partial: `zombie-s0small-crowd-ft1` (4.7) took the M5 team from 18% to 49% against `human-s0small-ft1` in 17 M with 8-10 zombies and 100% of its envs against that human, so learned zombies could improve against a learned human with that setup. Per-count rates of short3 are not in the summary. | D1 (per count), D3a, D4 |
| H5 | **Update too small or too averaged.** `approx_kl` ~0.002 per iteration. With 8 minibatches the zombie minibatch is ~9 k sequences x 64 = ~590 k / 8 ~ 74 k transitions (the human's ~12 k), so both learners take the same 32 optimizer steps per iteration on very different amounts of data. | Weak as a primary cause: entropy fell by 0.7 nats, so the policy moves; it moves in the wrong direction (H1/H2). A larger step would make the team worse faster. | KL and D3 trajectories |
| H6 | Team-reward credit assignment over up to 9 zombies; actor capacity (GRU 128, 0.17 M parameters). | No evidence: the crowd fine-tune learned with 8-10 zombies, same actor. | Only if D3 shows that no setup improves |

Diagnostics, in order (D1-D2 cost nothing, D4 minutes of CPU, D3 ~45 min of GPU):
- **D1** (zero cost, `crossplay.jsonl`): direct scores, caught and starved of the zombie starter and z0001-z0004 against h0002, per zombie count. Confirms "worse against the training opponent" without the Elo model (H1), and gives the per-count ceiling (H4).
- **D2** (zero cost, metrics database and `pool.json`): `episode_A/{caught,starved}` over the run (H3: starved share and its trend); the zombie side's decayed games `n` and scores per pool entry in `pool.json`, which give the share of catches by opponent (H1: is the scripted human above ~30% of the catch events?); `tactics_train/search_dispersion` and time to catch over the run (H2: falling dispersion means clumping).
- **D3** (GPU, three 10 M single-side zombie runs against the frozen h0002 snapshot, counts 3/6/9, ~15 min each, evaluated on the arena seeds): (a) the standard exploitability probe, `make probe-gpu ARGS="--run-id league-s0small-short3 --side zombie"` (from the learner's `latest.pt`, shaped env); (b) the same with zombie shaping off (`zombie_distance_shaping: 0`, `zombie_surround_shaping: 0`, new env config `configs/env/s0_small_sparse_zombie.yaml`); (c) optionally (a) from the zombie starter, to see whether the league's 40 M (entropy 1.22) lost plasticity. Reading: if (a) gains >= 5 pts against h0002, single-opponent training works and the league's data mix is the problem (H1); if (b) beats (a) by >= 3 pts, the shaping is (H2); if neither gains, the limit is in the game or the observation (H4), and D4 says which.
- **D4** (CPU, minutes, evaluation only, 384 episodes per setting): z0004 and the starter against h0002 with `noise.walk_radius_m: 100` (near-oracle hearing on a 75 m map) and separately with `zombie.speed_mps: 1.0`. The policies are out of distribution there, so the gains are lower bounds; a large gain from hearing and none from speed points to an information limit (fix: learned communication, the ablation of 4.1), the reverse to geometry (fix: counts, or the speed decision of section 7).

**Changes for `league-s0small-short4` (proposed 2026-11-28; changes 1 and 3 approved, change 2 dropped after D3).** Config `configs/train/league_s0small_short4_gpu.yaml` = short3 plus the changes below, 40 M env steps, arena alongside, D1-D3 first (change 2 depends on D3).

1. **Zombie learner without the scripted human in its training mix.** `league.scripted_share` accepts a per-learner mapping, `{human: 0.2, zombie: 0.0}` (a float keeps today's meaning for both); the key is the learner side, i.e. the share of the human learner's B episodes against scripted zombies and of the zombie learner's C episodes against the scripted human. Code: `LeagueConfig` parsing and the two `OpponentSlots` constructions in `train_league.train_stage` (`opp_h` gets the zombie learner's share); the scripted human stays in the pool for Elo and the trainer's `anchor/*` evaluation keeps measuring forgetting. This changes accepted decision D4 (scripted pinned at 20% of B/C episodes) for the zombie side only, so it needs the user's approval. If D2 shows the starter human and human-m4 also account for a large share of the C catches, additionally exclude entries below the learner's Elo from the zombie's PFSP (not proposed now).
2. **Zombie shaping off on `s0_small`, only if D3b beats D3a by >= 3 pts.** `env_config: configs/env/s0_small_sparse_zombie.yaml` (`zombie_distance_shaping: 0`, `zombie_surround_shaping: 0`; human food shaping unchanged). The starter's critic was fitted to shaped returns, so explained variance dips for the first iterations while `value_rms` and the critic refit. This also replaces the "Shaping: on" row of the `s0_small` gate (4.8.1) for the zombie side, a user decision. If D3 shows no difference, short3's env stays and change 2 is dropped.
3. **Zombie minibatches 8 -> 16** (~37 k transitions per minibatch, still 3x the human's; 64 optimizer steps per iteration at 4 epochs). Doubles the number of steps at the same lr floor, aiming at `approx_kl` ~0.004; the update's FLOPs are unchanged (~+0.2 s per iteration in kernel launches, estimated). Attribution: `train/approx_kl`.

Not changed: guard (freeze, 0.3 / 0.7, 2 windows), lr floor, group shares (a larger C share would add weak-opponent episodes unless change 1 is in), counts 3/6/9 (raising them is the H4 fallback and costs ~1.5x zombie update time).

**Go criteria for `league-s0small-short4`** (plus those of step 6):
- **Zombie against its target:** the final zombie snapshot's cross-play score against the latest human snapshot is at least 5 pts above the zombie starter's score against the same human (384 episodes on the arena seeds; Wilson intervals reported, about +/-4.6 pts at p = 0.3), and its caught rate alone is also higher (separates H3).
- **Zombie Elo:** final above the starter with non-overlapping intervals (as short3).
- **Zombie anchor (forgetting, since change 1 removes the scripted human from training):** caught against the scripted human >= starter - 10 pts (>= 0.67).
- **Human Elo:** final not below the starter.
- **Balance:** group A `s_z` over the last 10 M >= 0.25, no window below 0.1 after 10 M. If D1/D3 show that even the probe stays below 0.3 against h0002 (H4), this criterion is replaced by "`s_z` at 40 M at least 5 pts above its value when the guard first engages", and the count mix goes to the user.
- **Not just alternating:** `frozen_frac_human` <= 0.5.
- **Zombie learning rate:** median `approx_kl` over the last 10 M in [0.002, 0.03] (the median, since short3's minimum of 0.0018 failed on noise).
- **Throughput:** median >= 9.8 k env steps/s over iterations in which both sides update.
- Reported: per-count caught and starved in group A, share of the zombie learner's catches by opponent, search dispersion, time to catch; encircled fraction and catch sectors (evidence of emergent coordination only if change 2 removed the surround term).

On no-go with D3 showing that no single-side setup improves against h0002 either (H4), further league tuning is not the lever: the candidates are counts 6/9/12 on `s0_small` (as in the crowd fine-tune), the learned 4-dim zombie message of 4.1, or a user decision on the balance (zombie speed, walking noise radius), in that order of cost.

**Results of `league-s0small-short4` (2026-11-30): no-go** (`docs/reports/league_s0small_short4.md`). Change 1 worked as intended (0 scripted-human games for the zombie learner, anchor 0.77-0.82), but the zombie learner again ended flat against the learned humans: caught vs h0002 0.224 (starter) -> 0.302 (z0003, 30 M) -> 0.245 (z0004), Elo 1455 -> 1425, with zombie entropy falling steadily 1.84 -> 0.93. The guard froze the human from ~12 M to the end (`frozen_frac_human` 0.74, `s_z` 0.25-0.33 never reached the 0.35 release). Balance, anchor, `approx_kl` (0.0025) and throughput (10.0 k/s) passed. Since the run was close to the D3 probe setup for ~28 M steps (fixed human target) yet gained +2 pts where the probe gained +7 in 10 M, the leading explanation is an update too aggressive for the noisy catch signal (lr 3e-4 with 16 minibatches). Next run: `league-s0small-short5` (`configs/train/league_s0small_short5_gpu.yaml`: zombie lr 1e-4, 8 minibatches, `ent_end` 0.003; guard low 0.25, release [0.28, 0.65]), approved and run on 2026-11-30.

**Results of `league-s0small-short5` (2026-11-30): no-go, worse than short4** (`docs/reports/league_s0small_short5.md`). The new guard released the human once (~20 M, snapshot h0003, Elo 1578 vs the starter's 1414), after which `s_z` fell to 0.16-0.21 and the human was frozen again (`frozen_frac_human` 0.64). The zombie learner ended below its starter against the latest human (caught vs h0003 0.240 -> 0.193, Elo 1387 -> 1334), its entropy rose 1.92 -> 2.23 with `approx_kl` 0.0014, and the anchor dipped to 0.60 (0.664 in cross-play). With the zombie optimizer now varied in both directions (short4: entropy collapse, short5: entropy inflation) and the same outcome against learned humans, and with D4 and the per-count rates (~0.1 / 0.2 / 0.4 at 3 / 6 / 9), this is the no-go branch above: further league tuning at 3/6/9 is not the lever. Proposed, not approved: `league-s0small-short6` (`configs/train/league_s0small_short6_gpu.yaml`: short3 plus change 1, short5's guard and zombie counts 6/9/12, a balance decision for the user); after that, the zombie speed decision of section 7.

**Results of `league-s0small-short6` and `league-s0small-short7` (2026-12-01, RTX 3060): no-go** (`docs/reports/league_s0small_short6_short7.md`). short6 (counts 6/9/12, run with the user's go-ahead) passed the balance criteria (`s_z` 0.262 over the last 10 M, `frozen_frac_human` 0.26, anchor 0.875) but the zombie learner again ended below its starter (caught vs h0003 0.323 -> 0.276, Elo 1492 -> 1460). short7 (short6 plus the experimental `noise.spawn_noise` rule of section 3.5) gained early (z0002 Elo 1488 vs 1471) and faded (z0004 1430, `s_z` 0.222). Neither more zombies nor more information is the lever, consistent with D4. An evaluation-only speed probe with the short6 checkpoints (same report) gives, against h0004 at 6/9/12, caught 0.24-0.28 at 0.7 m/s, 0.31-0.35 at 0.75, 0.41-0.42 at 0.8 and 0.55-0.57 at 0.85 (humans not adapted to the new speed, so an upper bound); a shorter hunger interval adds starvation, not catches. Proposed, not approved: `league-s0small-short8` = short6 with `zombie.speed_mps: 0.8`, the zombie speed decision of section 7.

**Results of `league-s0small-short8` (2026-12-01): go** (`docs/reports/league_s0small_short8.md`). short6 with zombies at 0.8 m/s, approved by the user. The zombie learner ended above its starter against the learned humans (caught vs h0003 0.370 -> 0.510, Elo 1375 [1355, 1403] -> 1455 [1432, 1484]) with the anchor at 0.89, the human learner was never frozen and still improved (Elo 1150 -> 1439), and `s_z` over the last 10 M was 0.416 (min 0.353). Only the zombie `approx_kl` (0.0017) missed its band. The user then adopted 0.8 m/s as the default zombie speed (2026-12-01: `ZAI_PRD.md`, `Config`, `configs/env/default.yaml`), so the stage configs now run at 0.8; the starters and seeds were distilled at 0.7 m/s. `league-s0small-long1` (same config, 100 M steps) was stopped at 29.9 M steps by the user's request in favour of short9.

**Results of `league-s0small-short9` (2026-12-01): go, better than short8** (`docs/reports/league_s0small_short9.md`). short8 plus the spawn noise (`noise.spawn_noise`), requested by the user. The zombie learner improved with every snapshot (Elo 1409 [1384, 1435] -> 1554 [1529, 1583]; caught vs h0003 0.422 -> 0.604 and vs the newest human h0004 0.326 -> 0.492) without forgetting the human starter or the scripted human (anchor 0.92), while the human learner was never frozen and gained 350 Elo; `s_z` over the last 10 M was 0.532. Only the zombie `approx_kl` (0.0017) missed its band. Unlike at 0.7 m/s (short7), the spawn noise keeps helping once the human has adapted. The user then made the spawn noise a rule of the game (2026-12-01: `ZAI_PRD.md`, `noise.spawn_noise` on by default) and kept counts 6/9/12 on `s0_small`. `configs/train/league_m6_gpu.yaml` was updated with the short9 recipe (learners start from short9, probes off on the 12 GB card) and its first stage was run for 100 M steps as `league-m6-stage1` (next paragraph); S0 and S1 have not been run with the new rules. The gate of `league-m6-stage1` is judged under the rule of section 4.10.3 (2026-12-02), not under the +100 Elo and probe rows of 4.8.1.

**Results of `league-m6-stage1` (2026-12-02): inconclusive, leaning go** (`docs/reports/league-m6-stage1.md`, with the architect's analysis). First curriculum stage (`s0_small`, counts 6/9/12, 0.8 m/s, spawn noise, surround shaping), 100 M env steps on the RTX 3060 at ~8.2 k steps/s, single seed, paused at ~47 M and resumed. At the 100 M evaluation every condition of 4.10.3 is green and both sides pass by progress: human +20.5 pts against the last 3 zombie snapshots and Elo 1329 -> 1458, zombies +11.8 pts and Elo 1329 -> 1441 (intervals apart on both), anchors 0.807 survived / 0.849 caught, `s_z` 0.42 over the last 10 M, guard never engaged. Two reservations keep it from a pass: the gate needs two consecutive green evaluations (4.8.1) and the zombie progress is carried by the last snapshot alone (`z0009` at 90 M was +25 Elo with overlapping intervals, after 60 M at or below the starter), and the human anchor is 0.7 pt above its 0.80 threshold. The probes were still running and do not bind while both sides pass by progress. No hyperparameter, reward or guard change. Next: extend the run to 120 M steps for the evaluations at 110 M and 120 M, then a second seed (`seed: 1`, required by 4.10.6) before S0. `encircled_fraction` 0.214 was reached with the surround term on and is not evidence of coordination.

**Results of `league-m6-stage1` and `league-m6-stage1-seed1` at 120 M (2026-12-02): the seeds agree, go on the evidence, gate one green check short in each** (`docs/reports/league-m6-stage1-seed1.md` with the architect's analysis; seed 0 at 120 M in `docs/reports/league-m6-stage1.generated.md`). Same config, `--hold-stage`, seed 1 uninterrupted. At 120 M every condition of 4.10.3 is green in both and both sides pass by progress: human Elo 1320 -> 1469 and 1321 -> 1463 (+26.7 / +26.0 pts against the last 3 zombie snapshots), zombie Elo 1320 -> 1471 and 1347 -> 1452 (+7.5 / +6.6 pts), `s_z` 0.40 / 0.46, guard never engaged, no probe needed. Neither seed has two consecutive green checks: seed 0 went green, red on `survived`, green; seed 1 red on `progress_zombie` twice, then green. Reading: the human anchor sits at 0.79-0.85 against a 0.80 threshold with a 2 pt standard error at 384 episodes, and in both seeds the zombie snapshots stay at or below the starter until ~80-90 M and then rise at every snapshot, so the reds are noise at a threshold and the cadence of a late rise, not a regression; seed 1 also shows that seed 0's pause did not cause the late gain. The stage is not advanced on that reading: each seed is resumed from `league.pt` (streak 1 stored) with `--hold-stage` to 130 M, at most 140 M, and the gate passes with streak 2 in both. No hyperparameter, reward or guard change; `gate_episodes` goes from 128 to 384 per count for S1 (evaluation size, 4.10.4). S1 is to start as two seeds, one from each seed's learners, after the scripted baselines of the 100 m map are measured (the S1 zombie anchor needs 3 x `b_caught`). Tactics: H3 shows no effect of doors in either seed (-0.7 pt and 0.0 pt, upper bounds below the 3 pt threshold), Z4 passes in both (+7.4 and +12.6 pts); the trajectory analysis shows a human that escapes through the gap (`gap_escape_cos` 0.59 against 0.07 scripted) and zombies that cut more escape lines before a catch (0.89 against 0.75) but are not more around the human over the chase. Open points raised to the user, with a proposal for the tactic criteria in the report (nothing in 4.10 is changed): the scripted-vs-scripted reference changes both sides at once and confounds the zombie rows; `noise_response` "above scripted" (Z3) is near the metric's ceiling for the scripted bot; `risky_pickup_fraction` (H1) is expected to be ~1.0 by construction on the 100 m verdict map, which would make H3 decisive for the human side; `adjacent_no_catch` is flagged in ~11% of the learned episodes and is probably an over-sensitive flag (cumulative, wall-blind), pending the user's look at the exported replays.

**Results of `league-s1-10min-exp1` (2026-12-02): informative, no change to the S1 plan** (`docs/reports/league-s1-10min-exp1.md` with the architect's analysis). Exploratory league requested by the user: 40 M env steps on the 100 m map with 10 min episodes (`configs/env/s1_10min.yaml`, counts 8/12/16, 768 matches), learners from seed 0 of `league-m6-stage1` at 120 M, single seed, no gate. Neither condition set beforehand for changing the plan occurred: `s_z` 0.44-0.63 per tenth (0.461 over the last 10 M), guard never engaged; anchors survived 0.714 and caught 0.781 against 10 min scripted baselines of 0.115 and 0.221. The human gained against the zombies it trained with (+11.2 pts, Elo 1191 -> 1253) but not against the fixed zombie starter (score 0.413 vs 0.411, caught more, starving less). The zombie learner ended below its starter: Elo 1216 [1199, 1238] vs 1265 [1247, 1289], -14.5 pts head-to-head, caught 0.35 against the two newest humans where the starter catches 0.56, and -7.6 pts against the human starter. Not attributable in this run: both 75 m seeds showed the same dip (about -45 Elo at 40 M, 16-20 pts head-to-head at 50-60 M) and rose after ~80 M; the config has one stage with `max_steps = total_steps`, so the schedules ran 7.5 times faster than in S1 (human learning rate to ~0, both entropy coefficients to 0.001, zombie entropy 1.90 -> 1.26) and most of the Elo deficit is the last snapshot; and the episode length changed together with the map. No hyperparameter, pool, guard or shaping change for S1; zombie snapshots below the starter before ~80 M are expected. H3: survival is 3.3 pts higher without the close-door action ([-5.7, -0.8], 0.15 closes per episode, local escape 0.93), the third reading at or below zero; H1: pickup distance 9 m against 28 m for the reference, as on 75 m; Z3's door half was measured on 0.5% of the decisions; Z4 +7.9 pts; `noise_response` 0.70; `adjacent_no_catch` 0.124 as on 75 m. Raised to the user: keep 5 min episodes for S1 (the 10 min game showed the tactics of the 5 min game at half the episodes per step; catches come late, mean 277 s, so the cap is a balance lever towards the zombies if S1 ends human-dominated); H1, H3 and the door half of Z3 look unreachable by design on the 100 m map, where the pickup (100 m) and door-close (200 m) noise radii of the PRD cover the whole map. Tooling proposed (free): an evaluation-only H3 ablation with `noise.door_close_radius_m` at 200 / 50 / 20 on `s1.yaml`, the same pair evaluated at 5 min, the reference pair's `arena.tactics` metrics in the report's Tactics table (Z1 and Z2 cannot be judged without them), and ablations plus trajectory analysis at the 100 M mark of both S1 seeds.

**Results of the confirming resumes of `league-m6-stage1` (140.1 M) and `league-m6-stage1-seed1` (130.0 M) (2026-12-02): the `s0_small` gate passed in both seeds, S1 started** (architect's analysis in `docs/reports/league-m6-stage1-seed1.md`, "130 / 140 M confirmation"; generated reports at commits 6c901ec and 95456fa). Streak 2 in both with `gate_episodes: 384`, every condition of 4.10.3 green and both sides passing by progress: human Elo 1310 -> 1475 and 1314 -> 1467 (+25.2 / +25.6 pts against the last 3 zombie snapshots), zombie Elo 1315 -> 1517 and 1342 -> 1467 (+13.9 / +8.2 pts), anchors survived 0.851 / 0.830 and caught 0.891 / 0.855 at the trainer's 1152-episode checks (arena 0.854 / 0.820 and 0.904 / 0.839), forgetting 0.63-0.71, guard never engaged, no probe needed. Seed 1's human anchor is 2-3 pts above 0.80 (2.7 standard errors at the trainer's check), which is thin but green; the S1 human anchor is 0.60. A red on `balance` four iterations after seed 0's resume was a tooling artifact (every match restarts together on a resume, so the first episodes to end are quick catches and `s_z` read 0.96; seed 1's training metrics show the same spike) and is fixed by `gate_settle_caps: 2.0` (no gate check until two episode caps after a stage start or resume, commit c428ca5); commit afb340b makes a held stage whose gate passed advance at once on a resume without `--hold-stage`. Over the last 10-20 M the balance moved towards the zombies (learned-pair `s_z` 0.35 -> 0.50 and 0.41 -> 0.45) while the human flattened (last three snapshots within 15 / 21 Elo). S1 (100 m, 5 min, 8/12/16 zombies, 768 matches) runs as two seeds from the respective finals with the recipe unchanged; scripted baselines at the stage start are survived 0.451 and caught 0.194, so the S1 anchors are 0.60 and 0.582. Recommended for the S1 legs: `--hold-stage`, so that a seed whose gate passes does not enter `s1_verdict` before the other seed agrees and the gate is analysed. Expectations for the first S1 report (about 110 M of S1): streak 2 is not expected in either seed (on 75 m the first all-green check came at 100-120 M and the zombie snapshots stayed at or below the starter until 80-90 M), the continuation is to 150 M of S1; the two quantities nothing predicts are the zombie anchor against 0.582 at 5 min and `s_z` against the lower bound 0.25. Doors: the evaluation-only radius probe (`docs/reports/league-s1-10min-exp1.md`, follow-up) reads H3 at +1.0 / +0.2 / +0.3 pt with `noise.door_close_radius_m` at 200 / 50 / 20 m, so the hypothesis that the 200 m close noise is what makes doors useless is not supported for these policies and a smaller radius is no longer proposed; H3 is at or below +1.0 pt in eight readings (-0.9 pt in both seeds here), door use is falling with training (0.082 and 0.012 closes per episode, which caps H3 at about 1.2 pts in seed 1 whatever a close is worth), and the -3.3 pts of the 10 min experiment did not reappear at 5 min. Proposed diagnostics (free): H3 paired on the episodes in which a door is closed, and two human best-response probes against the frozen final zombies, with and without the close-door action, to tell whether doors have no value under the rules or the league does not find it. The user's decision point on doors stays at the H3 readings of both S1 seeds at 100 M.

**Results of `league-m6-stage1` on S1 at 250.0 M total steps, 109.9 M of the stage (2026-12-03): seed 0 off track on the zombie side, balance at the bound, a call to the user; not a failed gate** (architect's analysis in `docs/reports/league-m6-stage1-seed1.md`, "S1, seed 0, 110 M of the stage"; seed 1's first S1 leg was still running). Gate checks at 243.4 M and 247.4 M were red on `forgetting_zombie`, `regression_zombie` and `progress_zombie`; the human rows are green (Elo 1358 -> 1425, +9.3 pts, anchor 0.888 against a 0.451 baseline). The stage started even (`s_z` 0.47 over the first 10 M) and the zombie snapshots fell from the first one, 20-30 Elo each, to 144 below their starter at 60 M of the stage (1360 -> 1216), then rose to 1286 [1269, 1303] at 110 M; head-to-head they are 16.8 pts below the starter, and below it against every human in the cross-play, including the random human (0.417 against 0.682), the scripted human (0.729 against 0.828) and the human starter (0.289 against 0.357), so the loss is absolute and not co-adaptation. `s_z` as a 10 M mean fell under 0.30 at about 192 M and has been 0.25-0.27 since; the guard froze the human at 213.0-219.8 M and 234.6-244.4 M (15% of the stage), each freeze raising `s_z` by about half a point per million steps and the gain disappearing within 1-2 M of the release. The human did not pull ahead (+6 Elo at 200 M, and no gain against the zombie starter, which still scores 0.452 against the latest human), so on this evidence the map and the 5 min cap are not what limits the balance; the earlier rule "off track in both seeds means the map" is withdrawn. Not supported as causes: the entropy schedule (zombie entropy 1.58-1.60), the guard's timing (the trough came 13 M before the first freeze), the distance shaping. Leading hypothesis, untested: the zombie step size after a stage start, which builds fresh optimizers and restarts the schedules (learning rate back to 3e-4 from about 1.6e-4); the zombies improved in every period with a rate of about 2.2e-4 or less (short8, short9, the 75 m stage after 80 M) and declined at 2.4e-4 to 3e-4. Decisions (free set): seed 0 continues unchanged with `--hold-stage` to 290 M total (150 M of S1, where the zombie rate reaches its 1.5e-4 floor; on course if the latest zombie is at 1330 Elo or more and within 8 pts of the starter head-to-head); a separate 40 M run of the S1 stage from the 75 m finals with `zombie.lr: 0.00015` and `zombie.lr_floor: 1.0` tests the hypothesis against seed 0's own first 40 M (it worked if the 40 M snapshot is within 30 Elo of the starter); no change to guard, pool, entropy or shaping. If the test works, the zombie rate of `s1_verdict` (fresh optimizers, 100 M budget) needs a replicated decision, since its judged snapshots would otherwise come from inside the dip. Tactics on S1: over the chase the zombies are more around the human than scripted zombies facing the same human on every metric with separate intervals, without the surround term (`encircled_fraction` 0.111 against 0.057, `cutoff_pre_catch` 0.928 against 0.857), while Z1 as defined at the catch is not met and rests on about 20 reference catches; Z2 above the reference (44.3 against 32.2 m); `noise_response` 0.807; Z4 +9.6 pts. H3 -1.9 pts [-4.2, +0.3], the ninth reading without effect, with door use down to 0.003 closes per episode, which caps the criterion under 1 pt; H1 on the wrong side by 17.5 m (11.7 against 29.1 m); H2 met, so the human has 1 of 3. Raised to the user: the balance (recommended: keep the rules and decide with the continuation, the learning-rate test and seed 1's report), and the human tactic criteria as unreachable in their present form.

**Results of `league-s1-zlr-exp1` (2026-12-04): the learning-rate test did not work; the step-size hypothesis is closed, no default changes** (`docs/reports/league-s1-zlr-exp1.md` with the architect's analysis; config `configs/train/league_s1_zlr_gpu.yaml`). Stage S1 alone for 40 M steps from seed 0's 140.1 M learners, identical to the recipe except a constant zombie learning rate of 1.5e-4 (`zombie.lr: 0.00015`, `zombie.lr_floor: 1.0`); control: the first 40 M of S1 in `league-m6-stage1`. Between the two analyses above and this one, seed 1 at 103.5 M of S1 showed the same absolute zombie decline as seed 0 (-62 Elo, `s_z` 0.25-0.29, flat for 33 M) and seed 0 at 150 M read "stalled" (zombies 61 Elo and 12.5 pts below their starter, the guard freezing the human in 45% of the leg); both are in `docs/reports/league-m6-stage1-seed1.md`. Against the criteria written beforehand (worked: zombie Elo within 30 of the starter, caught 0.62 or more against the random human and 0.33 or more against the human starter, `s_z` over 30-40 M 0.42 or more; failed: 70 or more Elo below): the 30 and 40 M snapshots are 81 and 66 Elo below the starter (1252 and 1267 [1249, 1292] against 1333 [1309, 1358]; control -71 and -102), caught against the random human 0.393 and 0.305 (starter 0.695; control 0.549 and 0.529), against the human starter 0.312 and 0.336 (starter 0.378; control 0.349 and 0.268), `s_z` 0.362 (controls 0.373 and 0.328); the guard never engaged. By the letter the Elo row is on the boundary between failed and inconclusive; in substance the test failed: the decline came earlier (-89 Elo at 10 M against -35 and -1 in the two controls) and against the two bots the zombies never play it is two to three times the control's at every snapshot (random human -39 pts against -15 at 40 M, scripted human -18 against -6.5). Zombie entropy rose from 1.81 to 2.12 with `approx_kl` 0.0016, the signature of the two earlier runs that started the zombies at 1.5e-4 or less (short1, short5), and `noise_response` fell to 0.662 (0.74-0.81 in the main seeds); whether the control's entropy also rose in its first 40 M was not read (metrics database) and decides whether that part is specific to the low rate. What is the same at both step sizes is the balance trajectory and a 2 x 2 of starters and 40 M snapshots: the human learner is caught more by the old zombies than its starter was (+7.0 pts here, +14.0 in the control), the zombie learner catches the old human less (-4.2, -8.9), and the learned pair is a further 11.7 and 11.4 pts below what those two changes predict, i.e. the human specialises on the zombie lineage it faces in group A and that lineage does not answer; the human's +51 Elo in this run's fit is earned against the weakened zombie snapshots (score against the zombie starter 0.536 against 0.539). Decisions (free set): no replication from seed 1 (no default changes and the result reverses no verdict); the recipe keeps 3e-4 with the 0.5 floor; the earlier note that the zombie rate of `s1_verdict` needs a replicated decision is withdrawn, while the dip after every stage start (45-144 Elo for 50-80 M in six of six starts) remains unexplained and is raised to the user for that stage's 100 M budget. Next, in order: seed 1 to 280 M (running), the door diagnostic, the exploitability probes on seed 0's 290 M pair including a zombie best response started from the 140 M starter (`--init`), then two one-variable 40 M tests of the S1 start with the same control and with every row read on the mean of the 30 and 40 M snapshots: `league-s1-zent-exp1` (`zombie.ent_start: 0.0031`, the entropy coefficient continuing from the 75 m stage instead of restarting at 0.005) and `league-s1-shares-exp1` (`league.shares: [0.25, 0.375, 0.375]`, each learner taking 40% instead of 67% of its rows from the learner-vs-learner group, judged on the interaction term), then seed 0's slope leg to 340 M. If both tests fail and the zombie probe gap is under 10 pts, no free lever is left with evidence behind it and the balance of the verdict map (episode cap, zombie counts, zombie speed) goes to the user. Tactics here as in the main seeds: H3 -1.1 pt [-3.5, +1.2] with 0.013 closes per episode (twelfth reading at zero), H1 on the wrong side by 18.6 m, Z4 +8.8 pts [+6.6, +10.9], over the chase the zombies more around the human than the reference with separate intervals, at the catch below it.

**Results of `league-m6-stage1-seed1` on S1 at 280.0 M total steps, 150 M of the stage (2026-12-04): stalled; the two seeds agree at 150 M of S1; not a failed gate** (architect's analysis in `docs/reports/league-m6-stage1-seed1.md`, "S1, seed 1, 150 M of the stage"; generated report at commit 072ca7f). Against the criteria written beforehand (on course: zombie Elo within 30 of the starter, head-to-head -8 pts or better, `s_z` 0.27 or more with the human frozen in under half of the last 10 M, zombie anchor 0.582 or more at every check; stalled: 60 or more Elo below, or head-to-head below -12 pts): zombie Elo 1243 [1232, 1259] against 1306 [1295, 1320] (-63), head-to-head -15.8 pts (-14.6 at the trainer's check; -12.4 at 103.5 M), `s_z` 0.248 over the last 10 M with the human frozen in 3 of its 10 windows, zombie anchor 0.666 and green at all eleven checks. Every check of the leg was red on `forgetting_zombie` (0.437), `regression_zombie` and `progress_zombie`, six also on `balance`; the human rows are green (Elo +97, +17.1 pts, anchor 0.898). The zombie Elo has been flat for 80 M (nine snapshots within 1217-1256; +13 in this leg with overlapping intervals) while the human gained 40 Elo with its updates switched off by the guard in 34% of the leg (16 of 47 windows: 237.0-239.9 M, 261.6-270.4 M, 278.3 M to the end). The freezes buy nothing here: the largest zombie gain came with no freeze, and over the ten frozen windows `s_z` stayed at 0.25. As in seed 0 the zombies gain in absolute terms against humans 40 M or more old (caught 0.241 at the trough, 0.339 now, starter 0.403) and not against the three newest (0.24 against the starter's 0.40) or the scripted human; the zombie starter still catches the latest human in 0.396 of the episodes (the learned zombies 0.224), and the interaction term of the learning-rate analysis is -15.6 pts here and -11.7 in seed 0 at the same stage age. Seed 0 at 150 M for comparison: -61 Elo, -12.5 pts, `s_z` 0.280, human frozen in 45% of its leg. Status: streak 0 in both seeds, so nothing advances; both are at half of the stage's 300 M, so the gate has not failed at its maximum budget; the seeds do not disagree. Neither lineage reaches the gate on the unchanged recipe at these rates, and by the rule written beforehand neither gets further unchanged budget, except seed 0's slope leg to 340 M; seed 1 gets a leg to 330 M only if that one reads on course. Decisions (free set): none changed; the order stays door diagnostic, `league-s1-zent-exp1`, `league-s1-shares-exp1`, the exploitability probes (seed 0's two before its slope leg is queued, seed 1's on its 280 M pair), seed 0 to 340 M. Tactics: H3 +0.8 pt [-1.4, +3.0], the thirteenth reading at zero, with door use unchanged (0.003 closes per episode in the arena, none in the 768 trajectory episodes; the 48 door replays the arena exported are the cap of 4 per snapshot drawn from about 0.3% of several thousand episodes, not more door use); H1 on the wrong side by 18.2 m; H2 met; Z4 back above its threshold at +6.6 pts [+4.6, +8.6] (+4.0 at 103.5 M); over the chase the zombies more around the human than the reference with separate intervals, at the catch mixed; `noise_response` 0.742; `adjacent_no_catch` 10.7%. Raised to the user, not decided: the balance of the verdict map with both seeds in (recommendation unchanged: decide after the two tests and the probes), and, on the user's question about a reward for entering a house and closing the door, that it is a new reward term for a measured behaviour, that it can only help if the door diagnostic shows doors have value which the league does not find, and that seeding the league human from the with-doors best response is the route to try before a reward.

**Results of the door diagnostic on seed 0's 290 M pair (2026-12-04): it does not separate the rules from exploration; H3 stays open** (architect's analysis in `docs/reports/league-m6-stage1-seed1.md`, "Door diagnostic on seed 0's 290 M pair"; `arena.door_probe`, S1, counts 8/12/16, two human best responses of 20 M steps against the frozen final zombies, 3072 episodes per arm). Survived: learner 0.745 with doors and 0.729 with the close-door action masked (+1.6 pts [-0.6, +3.8], the fourteenth H3 reading at zero); best response trained with doors 0.797, trained with the action masked 0.789 (+0.7 pt [-1.3, +2.7]). By the letter of the criterion written beforehand (a gap of 3 pts or more is a training question, no gap a rules question) this is "no gap", but its premise failed: the best response with doors closes a door 0.0023 times per episode (about 7 closes in 3072 episodes, half of the learner's 0.0046), so both arms are the same door-free behaviour and PPO from the league human did not explore the action. The measured gap is a lower bound on the value of doors against these zombies, limited by the search, not the upper bound the earlier note called it (that note holds only for a value actually found, against zombies that then adapt); the radius probe of 2026-12-02 has the same blind spot. Separately, both best responses survive 5.2 pts [+3.1, +7.3] and 6.1 pts more than the league human against the frozen zombies (caught 0.17 against 0.22): the human's slack against its latest opponent, inside the 20 pt exploitability limit, and one more sign that the balance leans further to the human than the learned pair shows. Proposed (free set, evaluation only, CPU): `arena.door_script`, the league human with a scripted door manoeuvre forced from the simulator's state (trigger at a nearest zombie within 4 / 8 / 15 m and a door reachable 2 s ahead; pass through and close behind, or hold and close at the door the zombies arrive at), each variant against its own control with the close masked and against the plain learner, the best variant confirmed on fresh seeds with 4096 episodes per arm, plus one arm with `noise.door_close_radius_m: 20`. Criteria written beforehand: script with the close at least 2 pts above the plain learner = doors have value and the league does not find it (next: distil the door-user into a human starter, no reward term); only at least 3 pts above its masked control = local value (next: the best-response pair from a distilled start); upper bound under 3 pts in every variant = a rules question. No decision on H3, on a door reward or on the door rules is recommended to the user before that result; the queue is unchanged.

**Results of `league-s1-zent-exp1` (2026-12-04): the entropy test failed; the zombie entropy ended in the collapse range; no default changes** (`docs/reports/league-s1-zent-exp1.md` with the architect's analysis; config `configs/train/league_s1_zent_gpu.yaml`). Stage S1 alone for 40 M steps from seed 0's 140.1 M learners, identical to the recipe except `zombie.ent_start: 0.0031` (the coefficient continuing from the 75 m stage instead of restarting at 0.005); control: the first 40 M of S1 in `league-m6-stage1`. Against the criteria written beforehand, on the mean of the 30 and 40 M snapshots (worked: zombie Elo within 30 of the starter, caught 0.62 or more against the random human and 0.34 or more against the human starter, `s_z` over 30-40 M 0.42 or more; failed: 70 or more Elo below or `s_z` 0.38 or less): zombie Elo -110.5 (1261 and 1230 [1212, 1256] against 1356 [1334, 1379]; control -86.5, learning-rate test -73.5), caught against the random human 0.627 (starter 0.708; control 0.539, learning-rate test 0.349), against the human starter 0.291 (starter 0.388; control 0.309), `s_z` 0.295 (controls 0.373 and 0.328); the guard never engaged. Failed on both clauses. Zombie entropy was 1.70 in the first tenth (so most of the rise at a stage start comes with the new map and pool, not with the restarted coefficient, which corrects the follow-up of the learning-rate report) and 1.17 in the last tenth and as the late median, below the 1.3 written beforehand as a collapse; when it passed 1.3 is not in the report (per-10 M entropy from the metrics database requested, not blocking). It is a collapse by the number only: against the bots these zombies are the best of any S1 start (scripted human 0.813 against the starter's 0.820, `noise_response` 0.768, `adjacent_no_catch` 5.2% against 10.3% in the learning-rate test, Z4 +6.3 pts [+4.3, +8.3]). Across four entropy paths over 30-40 M of an S1 start (2.09 in the learning-rate test, 1.74 and 1.62 in the two seeds, about 1.17 here) the losses against the bots are monotone in the entropy (random human -34.6, -14.3 and -8.2 pts from the starter; scripted human -16.5, -4.8 and -0.8), while the quantities the gate reads do not improve as it falls (Elo -73.5, -86.5, -93.5, -110.5; `s_z` 0.362, 0.373, 0.328, 0.295): entropy inflation explains the dip against opponents that do not adapt and is out as the cause of the decline against the starter. The 2 x 2 of starters and 40 M snapshots: the human learner is caught 12.0 pts more by the old zombies than its starter was, the zombie learner catches the old human 10.4 pts less, and the interaction is -20.9 pts (-21.8 with the 30 M snapshots) against -11.4 in the control and -11.7 in the learning-rate test; the difference to the control is 9.5 pts with a standard error of about 7, so larger but not established, in the direction of a sharper team being easier to specialise against. Both learners end worse against the frozen opponent they played most (human score against the zombie starter 0.477 against its starter's 0.538 over 10 325 games; zombies against the human starter 0.284 against 0.388 over 12 485 games), in all three runs: the starters in the pool do not hold either learner in place, the group A opponent does. Mutual specialisation is the only reading left; it does not explain why the zombie side always loses the exchange (the zombie learner is below its starter against every human, the current one included), which is what the probes measure. Decisions (free set): `zombie.ent_start: 0.0031` is not adopted and the note that the coefficient must not restart at the switch to `s1_verdict` is withdrawn; no replication (failed, no default changes, differences far over 6 pts); the order is unchanged: `league-s1-shares-exp1` (running, criteria unchanged; it runs at the recipe's entropy, so its bots' columns are expected at the control's level), the exploitability probes on both seeds, then seed 0's slope leg to 340 M. With this test failed, "no free lever left with evidence behind it" now depends on the shares test and the zombie probe gap alone; the balance of the verdict map stays raised to the user with the recommendation to decide after those. Tactics as in the main seeds: H3 -0.6 pt [-2.8, +1.7] with 0.003 closes per episode (the door question is analysed with the forced door-user evaluation), H1 on the wrong side by 18.4 m, H2 met, over the chase the zombies more around the human than the reference, at the catch below it.

**Results of the forced door-user evaluation on seed 0's 290 M pair (2026-12-04): branch C, a rules question; H3 is unreachable by design under the current rules; a call to the user** (architect's analysis in `docs/reports/league-m6-stage1-seed1.md`, "Forced door-user evaluation"; `arena.door_script`, S1, counts 8/12/16, the league human with a scripted override against the frozen latest zombies, each variant against a control with the same movement and the close masked; sweep of 9 variants at 3072 episodes per arm, confirmation of 8P / 8H / 8T on fresh seeds at 4098 per arm). Survived, close minus masked control: pass through and close behind (P) -4.9 / -8.8 / -8.3 pts at triggers of 4 / 8 / 15 m, hold inside (H) -7.3 / -11.2 / -11.5, trap (T, added at the user's request: lure zombies in by one door, leave by the twin and close it from outside) -1.2 / +0.5 / +0.5; confirmation 8P -7.1 [-8.6, -5.5], 8H -11.4 [-12.9, -9.8], 8T -0.9 [-2.1, +0.2]. Every upper bound is below 3 pts, the loss is all in caught, and the scripts with the close are 10-35 pts below the plain learner (72.5% / 74.3% survived), most of it the script's own trip to a house (masked controls 6-31 pts below the learner, starvation 8-31% against 4.7%), so only close minus control is informative. With `noise.door_close_radius_m: 20`: 8P -1.8 [-3.3, -0.3], 8H -4.7 [-6.2, -3.3], 8T +1.6 [+0.6, +2.7]; the 200 m close noise therefore accounts for 60-75% of the loss in P and H (4-6 pts of survival for each close per episode), which corrects the "not supported" reading of the radius probe of 2026-12-02 (taken on policies that did not close), and what remains at 20 m is attributed, unverified, to the twin door (a house can never be shut) and to one human against 8-16 zombies (a close stops only the followers; the trap removes 1.2 zombies for one detour). The trap's gain at 20 m is one unreplicated arm under 6 pts. With the league (door use 0.15 -> 0.003 closes per episode over training) and the 20 M best response this is the third search that finds no use of doors worth 3 pts; a better door user is narrowed, not excluded. Consequences: a human that does not close doors is right under these rules, so H3 as written cannot be met and the human side cannot reach 2 of H1-H3 (H1 on the wrong side by 18 m, same suspected cause in the 100 m pickup radius); the door reward, the distilled door-user starter and the high-entropy interaction head are off the table unless a rule changes and the script then reads A or B. Raised to the user, not decided: (a) keep the rules and redefine or waive H3, (b) a smaller door-close noise radius (200 m was 40% of the 500 m map; 40 m in proportion), (c) the twin-door rule off (needs a simulation switch, and by itself lets a human with food shut itself in for a whole episode), (d) other door rules (simulation changes). Recommended before the decision (free set, evaluation only, CPU): 8T and 8P at close radii 0 / 40 / 100 on the confirmation seeds, 8P and 8T with the 20 m arm on seed 1's 280 M pair (replication), and a fuller trap (`--trap-wait-s 15 --trap-min-zombies 2`); criteria written beforehand in the report (the radius is a sufficient lever only if 8T reaches +3 pts with the lower bound above zero at 40 m or more). Expected recommendation if it does not: (a), with H3 replaced and H1 settled in the same decision. No default, queue or recipe change. **Follow-ups F1-F3 (2026-12-04, same report, "Door follow-ups F1-F3"; 4098 paired episodes per arm): the radius is not a sufficient lever and branch C replicates on seed 1.** 8T close minus control at radii 0 / 20 / 40 / 100 m: +2.2 [+1.2, +3.2] / +1.6 / -0.2 / -0.1; 8P: +0.1 [-1.2, +1.5] / -1.8 / -3.6 / -5.7, so the harm of a close behind the human is all noise (correcting the twin-door attribution above for P; H was not run at radius 0) and a silent one is worth nothing; seed 1's 280 M pair at 20 m: 8T +1.5 [+0.5, +2.6], 8P -3.4; a fuller trap (2.25 zombies inside, 0.22 closes per episode) +0.8 [+0.1, +1.5]. No radius makes H3 reachable as written, so (b) is ruled out for that purpose; the architect's recommendation to the user is (a), H3 redefined (candidate: escape through the gap of an encirclement, from `arena.trajectory`) with H1 settled in the same decision, no further measurement needed; (c) and (d) are unmeasured simulation changes, worth a design only if the user wants doors to matter by rule. Not decided; no default, queue or recipe change.

#### 4.8.10 Risks

- **S0 catchability against a learned human** (risk 1 of section 8, still open): the S0 zombie gate may not pass even with 4-8 zombies. Fallbacks, in order: `food_near_spawn_count: 3` on S0 (early pickup noise, as on `s0_small`); an intermediate 110 m stage; higher counts. Each is a user decision at the failed gate.
- **Simultaneous learning instability in group A** (both sides chasing each other): mitigated by groups B/C, the guard, and lower learning rates (start at the fine-tune values 1e-4 / 1.5e-4).
- **Cold pool:** early in a stage the pool holds only seeds, so PFSP has little to choose from; the 20% scripted share and the distilled seeds cover this.
- **Distillation fidelity of recurrent teachers:** the teacher's hidden state comes from its own adapted observations, the student's from v2. DAgger keeps the student's state distribution on-policy; if KL stays high, the fallback is retraining with the M4/M5 recipes (~8 h).
- **Arena and probe contention** with the trainer for cores and the GPU: thread budgets are fixed (17 / 3 / 4 torch), and probes run at gates or with the league slowed.
- **Non-transitivity:** Elo hides cycles; the cross-play matrix and the forgetting check are the guard, not Elo alone.
- **Starvation-dominated outcomes** (risk 2 of section 8): visible as `league/starvation_alarm`; zombies get no reward from it, so the league can stall without either side "winning".
- **Throughput:** if the optimizations deliver less than estimated, S1 takes ~27 h; M6 acceptance does not require passing `G(S1)`.
- **Weak opponents dominating the sparse signal** (short3 diagnosis, 4.8.9): an opponent that is easy to beat produces most of the wins in the batch even at a small episode share, so a learner can improve against the scripted bot and the pool's weakest entries while getting worse against the opponent that matters. Check the share of wins by opponent on every league run, not only PFSP weights.

#### 4.8.11 Decisions

Accepted by the user on 2026-11-27: the recommended option of each row below (D1 a, D2 a, D3 a, D4 a with b as an ablation, D5 a after M6.0, D6 a, D7 a, D8 a, D9 a). D6 was revised on 2026-12-02 by section 4.10.3 (probes run sequentially at gate checks, with the trainer stopped).

| # | Decision | Options | Recommendation |
|---|---|---|---|
| D1 | Starting checkpoints after layout v2 | (a) distill the four teachers through the adapter (~1 h GPU); (b) from scratch inside the league; (c) re-run the M4/M5/4.7 recipes on v2 (~8 h); (d) first resume `zombie-s0small-crowd-ft1` to 100 M on v1 (+4 h), then (a) | (a) |
| D2 | Absolute position in the actors | (a) keep `x, y` (`/500`) in the layout but exclude them from the actor input; (b) feed them to the actor; (c) remove them from the layout (bots read the state instead) | (a) |
| D3 | S0 for M6 | (a) zombie counts 4/6/8 and the relative gate of 4.8.1; (b) original 2-4 with the relative gate; (c) original 4.4 gate (> 60% caught) | (a) |
| D4 | PFSP weighting and scripted share | (a) `(1 - p)^2` + 10% uniform, scripted pinned at 20% of B/C episodes; (b) `p (1 - p)` as in 4.3 | (a), with (b) as an ablation |
| D5 | Throughput work before S1 | (a) optimizations 1-4 of 4.8.3 (~2-3 days of development; S1 ~13 h instead of ~27 h); (b) only what M6.0 shows is cheap, accepting ~5 k env steps/s on S1 | (a), after M6.0 confirms where the time goes |
| D6 | Exploitability probe cadence | (a) at every gate check and every 200 M steps, 10 M steps per side; (b) only at gates; (c) every 100 M steps | (a) |
| D7 | Arena placement | (a) second process in the trainer container, same GPU, 3 sim threads; (b) separate CPU-only `arena` container (section 6) | (a) for M6; (b) once the gRPC path lands in M7 |
| D8 | S1 definition | (a) 300 m, 6 houses, 45 food, 75 m spawn, 10 min, counts 8/12/16; (b) section 4.4 as written (30 food, 4-8 zombies) | (a) |
| D9 | v1 ONNX models in `data/models/` | (a) move to `data/models/legacy/` (not listed); (b) delete; (c) keep (the server rejects them on `obs_dim` and logs it) | (a) |

### 4.9 M7 plan: gRPC agents and first-person view

Status: accepted by the user on 2026-11-28 (the recommended option of every row in 4.9.10, E1-E13 all (a)); implemented on branch `m7` in the order M7.0-M7.5. M7 runs in parallel with M6, which stays open (zombie-balance runs on the GPU, 4.8.9); every M7 sub-milestone is CPU-only and runs on the pilot or the GPU server's CPU without touching the GPU. Six sub-milestones, each runnable and testable on its own: **M7.0** protocol, code generation and `GetInfo`; **M7.1** remote sides in the server's match loop (lockstep); **M7.2** `zai_agent` Python client, `make play` and the observation parity test; **M7.3** realtime mode, exposure (token, TLS), CPU `arena` container and the league showcase; **M7.4** first-person mode of the 3D view with per-snapshot visibility; **M7.5** acceptance run and docs. M7.4 does not depend on M7.0-M7.3 and can be done first or in parallel. The sketch in section 5.2 predates M3-M6 and is superseded by 4.9.2-4.9.3.

#### 4.9.1 What gRPC is for now that the server runs ONNX

Since M3/M6 the server plays trained models in-process (`policy.rs`, tract, ONNX exported by `arena.export_model`), so viewer matches need no external process. gRPC adds a fourth side type, **remote**, for what the in-process path cannot do:
- **PyTorch checkpoints without export:** league pool snapshots (`pool/{human,zombie}/*.pt` are actor-only and never exported), any `latest.pt` / `itNNNNNN.pt`, and **v1 checkpoints** through `zai_env.legacy.adapt_v1_*` on the client (ONNX export refuses v1; the server rejects v1 models).
- **The PRD requirement** that both models communicate with the game server (section 7 #17), demonstrated by the arena container driving live matches.
- **Future agents** in other languages or processes (a keyboard client through a bridge, a JAX policy), against the same contract: raw f32 observation bytes written by `zai_sim::obs`, layout and version announced by the server.

In-process ONNX stays the default for viewer matches and the New match form (`make up` alone keeps working). Training and the Elo arena stay in-process (`VecEnv`), because gRPC is 15-40x slower for batched evaluation (4.9.4).

#### 4.9.2 Protocol (`proto/zai/v1/agent.proto`)

```proto
syntax = "proto3";
package zai.v1;

service AgentService {
  rpc GetInfo(GetInfoRequest) returns (ServerInfo);           // versions, layouts, action dims
  rpc CreateMatch(CreateMatchRequest) returns (MatchCreated); // same semantics as POST /api/matches
  rpc Play(stream ClientMessage) returns (stream ServerMessage); // one stream per (match, side)
}

enum Side { SIDE_UNSPECIFIED = 0; SIDE_HUMAN = 1; SIDE_ZOMBIES = 2; }

message GetInfoRequest {}
message LayoutBlock { string name = 1; uint32 start = 2; uint32 len = 3; }
message SideSpec {
  uint32 obs_dim = 1;                  // HUMAN_OBS_DIM / ZOMBIE_OBS_DIM of this build
  repeated LayoutBlock blocks = 2;     // from HUMAN_LAYOUT / ZOMBIE_LAYOUT (obs.rs)
  repeated uint32 action_dims = 3;     // human [17, 3], zombie [17] (MOVE_ACTIONS, INTERACT_ACTIONS)
}
message ServerInfo {
  string version = 1;                  // zai_sim::VERSION
  uint32 protocol = 2;                 // 1
  uint32 obs_version = 3;              // OBS_VERSION
  SideSpec human = 4;
  SideSpec zombie = 5;
  string base_config_json = 6;         // server base config after env overrides
}

message CreateMatchRequest {
  string config_json = 1;              // partial config merged over the base (Rust validates)
  optional uint64 seed = 2;
  string human = 3;                    // "remote" | "scripted" | "random" | "policy:<model id>"
  string zombies = 4;
  float speed = 5;                     // 0 = unthrottled (proto default), else x0.25-x16
  bool auto_restart = 6;
  bool realtime = 7;                   // only with remote sides and speed > 0 (4.9.3)
  bool deterministic = 8;              // in-process policy sides only
}
message MatchCreated { string match_id = 1; }

message ClientMessage { oneof msg { Join join = 1; Actions actions = 2; } }
message Join {
  string match_id = 1; Side side = 2;
  uint32 protocol = 3; uint32 obs_version = 4; uint32 obs_dim = 5;  // refused on mismatch
  string agent_name = 6;               // stored in MatchInfo and replays, e.g. "league-x/h0003"
}
message Actions {
  uint32 episode = 1; uint32 tick = 2;
  bytes actions = 3;                   // u8: human [movement, interact], zombies [N]
}

message ServerMessage {
  oneof msg { Joined joined = 1; EpisodeStart start = 2; Observation obs = 3;
              EpisodeEnd end = 4; MatchEnd match_end = 5; }
}
message Joined { string match_id = 1; Side side = 2; bool realtime = 3; float decision_dt = 4; }
message EpisodeStart { uint32 episode = 1; uint64 seed = 2; uint32 num_agents = 3; string config_json = 4; }
message Observation {
  uint32 episode = 1; uint32 tick = 2; uint32 num_agents = 3; uint32 obs_dim = 4;
  bytes obs = 5;                       // little-endian f32 [num_agents, obs_dim]
  bytes mask = 6;                      // human: 20 x u8 (17 move + 3 interact); zombies: empty
  repeated float reward = 7;           // per agent, of the step that led here (0 at tick 0)
  uint64 state_hash = 8;               // Env::state_hash after that step (parity, desync debugging)
  float time = 9;
  uint32 deadline_ms = 10;             // realtime only: time left to answer; 0 in lockstep
}
message EpisodeEnd {
  uint32 episode = 1; string outcome = 2; uint32 ticks = 3;
  repeated float reward = 4; uint64 state_hash = 5; string replay_id = 6;
}
message MatchEnd { string status = 1; string reason = 2; }  // finished | stopped | failed
```

- Nothing in the protocol hardcodes a dimension: clients read `obs_dim`, `blocks` and `action_dims` from `GetInfo`, and `Join` carries the client's `protocol`, `obs_version` and `obs_dim`. A mismatch is refused with `FAILED_PRECONDITION` (message names both versions) before the first observation, so a layout v3 from M6 (zombie observation) changes no proto field.
- `EpisodeStart.config_json` is the effective config (`serde_json` of `env.config()`, f32 values round-trip exactly), so a client can rebuild the same `zai_sim.Env` and the v1 adapter gets its map size.
- Sizes per decision: human 2.4 KB, zombies 1.1 KB per zombie (22 KB at 20).
- Status codes: unknown match `NOT_FOUND`; side not remote or already joined `ALREADY_EXISTS`; wrong action length or out-of-range value `INVALID_ARGUMENT` (the match fails); missing or wrong token `UNAUTHENTICATED`; remote match cap reached `RESOURCE_EXHAUSTED`.

#### 4.9.3 Server: remote sides in the match loop

- **Stack:** `tonic` 0.14 + `prost` 0.14 + `tonic-prost`; `build.rs` in `zai-server` with `tonic-prost-build` (server and client code, the client for `tests/grpc.rs`), `protoc` from the `protoc-bin-vendored` build dependency (amd64 and arm64; no system package in any image). `server.Dockerfile` copies `proto/`. New modules: `grpc.rs` (service, token interceptor), `remote.rs` (`RemoteSlot`: join state, `mpsc` channels in both directions).
- **Listener:** a second listener on `ZAI_GRPC_ADDR` (default `0.0.0.0:50051`) in the same process and runtime, sharing `AppState` (matches, replay store, model store); `main.rs` serves axum and tonic with `tokio::try_join!` and one shutdown signal. `lib.rs` exposes `grpc_service(state)` so tests bind both on `127.0.0.1:0`.
- **`Agent::Remote`** (JSON `"remote"`, also accepted by `POST /api/matches`), `MatchRequest.realtime`. `MatchStatus` gains `waiting` (until every remote side has joined); `MatchInfo` gains `remote: {human, zombies}` (`waiting | joined | left`, null for non-remote sides), `agent_names` and `late_actions`. `ReplayAgent::Remote` with the `agent_name` in `human_model` / `zombie_model`. Mirrored in `web/src/types.ts`.
- **Two-phase drivers.** `HumanDriver` / `ZombieDriver` get `Remote(RemoteSlot)`; one decision becomes `request(&env)` (remote: send `Observation`; bot or ONNX: compute immediately) then `receive().await`, with both sides requested before either is awaited, so the two clients' latencies overlap. With `speed > 0` the throttle sleep runs concurrently with the wait (step at `max(throttle deadline, actions received)`), so client inference is hidden behind the throttle.
- **Lockstep (default for remote sides):** the server waits for the `Actions` of `(episode, tick)`; timeout `ZAI_REMOTE_TIMEOUT_S` (default 30 s) fails the match. `speed = 0` is unthrottled evaluation, as for bot matches.
- **Realtime (`realtime: true`, needs `speed > 0`):** deadline = `decision_dt / speed` after the observation is sent (500 ms at x1, 31 ms at x16), sent as `deadline_ms`. A side without an action by the deadline repeats its last applied movement with interact `NONE` (tick 0: `STAY` / `NONE`); late actions for an old tick are dropped and counted in `late_actions`. The replay logs the applied actions, so re-simulation stays exact.
- **Joins and lifecycle:** remote sides must join within `ZAI_REMOTE_JOIN_TIMEOUT_S` (default 60 s), else the match fails with `"remote <side> did not join"`. With `auto_restart`, joined streams stay open across episodes (`EpisodeEnd`, then `EpisodeStart`). Viewer pause stops sending observations (lockstep waits); stop sends `MatchEnd{stopped}`. A disconnect fails the match (`MatchEnd{failed}` to the other side), the unfinished episode is discarded (no replay), and there is no reconnect in M7. At most `ZAI_MAX_REMOTE_MATCHES` (default 8) concurrent matches with a remote side.
- **Sampling is client-side.** The server only applies action indices (range-checked; masked human actions are no-ops in `Env::step`, as in training). This keeps each client's semantics (`deterministic`, v1 adapter, scripted Python bots) and puts the RNG where the policy lives.

#### 4.9.4 Python client, showcase and containers

- **`zai_agent`** (already listed in `pyproject.toml`): `zai_agent/proto/` holds the generated `agent_pb2.py`, `agent_pb2_grpc.py` and `.pyi` (grpcio-tools, protoc's `-I zai_agent/proto=proto/zai/v1` mapping so the stubs import package-relative), `client.py` (`Client(target, token=None, tls_root=None)`: `info()`, `create_match(...)`, `play(match_id, side, policy, name)` yielding episode results; `grpc.aio`, one task per side, so one process can drive both sides), `compat.py` (refuses unless server `obs_version` == local `zai_sim` `OBS_VERSION` and `obs_dim` matches `zai_env.layout`; checkpoints of another version play only through `zai_env.legacy` with `EpisodeStart.config_json`), `policies.py` (adapters with batch 1 around `RecurrentHumanPolicy` / `RecurrentZombiePolicy.from_checkpoint(..., config=...)`, the Python scripted and random bots of `zai_rl.bots`), `play.py` (CLI).
- Dependencies: `grpcio` and `protobuf` in `pyproject.toml` (both have manylinux amd64 and aarch64 wheels); `grpcio-tools` pinned in the dev image only, to the same protobuf major as the runtime pin (generated code checks the runtime version). `make proto` regenerates the stubs in the dev container; `make lint` fails if regenerating changes them.
- **CLI:** `python -m zai_agent.play --server server:50051 --human <ckpt.pt|scripted|random> --zombies <...> [--match ID] [--config configs/env/s0.yaml] [--speed 4] [--realtime] [--episodes N] [--deterministic]`. Without `--match` it creates the match with both given sides remote; with `--match` it joins one side of an existing match.
- **Showcase:** `python -m arena.showcase --run-id <league>` follows `pool.json`, keeps one `auto_restart` remote match of the latest human vs the latest zombie snapshot on the current stage's env config at x1-x4, and recreates it when a newer snapshot appears. This is the live "what the league plays now" view, without exporting pool snapshots to ONNX.
- **Containers:** new compose service `arena` (profile `arena`), image `zai-trainer` (whichever build exists; on the GPU server the cu126 image runs CPU-only), no GPU reservation, `CUDA_VISIBLE_DEVICES=""`, `cpus: 2` so it cannot starve the league, `ZAI_GRPC_TARGET=server:50051`, `checkpoints` mounted read-only. Make targets: `proto`, `play ARGS=...`, `showcase ARGS=...` (and `-gpu` variants reusing the cu126 image, as `export-replays-gpu`).
- **Throughput (estimates, measured in M7.2).** One lockstep match with CPU PyTorch clients: ~1-2 ms per decision (two ~0.4 ms forward passes, protobuf, localhost RTT) -> ~500-1000 decisions/s, a 20 min S2 episode (2400 decisions) in 3-5 s; realtime needs only 2-32 decisions/s. Elo cross-play over gRPC: one matchup (384 episodes of up to 600 decisions on S0) takes ~1-4 min with 8 concurrent matches (GIL-bound client), so the ~26 matchups per snapshot pair take 30-90 min instead of 2-4 min in-process. Hence decision E11.

#### 4.9.5 Observation parity test

The row-9 criterion "obs parity with training verified by a hash test", made concrete:
1. **Rust (`crates/zai-server/tests/grpc.rs`, tonic client):** human and zombies remote on S0, `s0_small` and the defaults, random actions from a seeded `ChaCha8Rng`; at every tick the received `obs` bytes equal `write_human_obs` / `write_zombie_obs` of an `Env` stepped locally with the same seed and actions, and `state_hash` matches. Catches server-side bugs without Python.
2. **Python (`python/tests/test_grpc_parity.py`, against a real server):** both sides driven by `zai_agent` with randomly initialized actors (`torch.manual_seed(0)`, dims from `zai_env.layout`, so no fixture to regenerate when M6 changes a layout), one sampled and one deterministic episode per config. Per tick the client records `blake2b-64` of the obs and mask bytes, `reward`, `state_hash` and the actions it sent. Then `zai_sim.Env(start.config_json, start.seed)` replays the actions; per tick the hashes of `human_obs().tobytes()`, `zombie_obs().tobytes()`, `human_mask()` and `state_hash()` must match exactly, rewards bit-exactly, and the outcome at `EpisodeEnd`. In the deterministic episode, the in-process `Recurrent*Policy` fed the local observations must choose the same actions that went over the wire (training path == gRPC path end to end). Finally `GET /api/replays/{replay_id}` holds the same action log and its re-simulation reaches `EpisodeEnd.state_hash`.
3. **Version guard:** a `Join` with `obs_version - 1` or a wrong `obs_dim` gets `FAILED_PRECONDITION` and no observation.

Byte equality across two builds (server binary, `zai_sim` wheel) holds because both come from the same crate, rustc 1.88 and target arch, with no fast-math, and both runtime images are bookworm (same glibc `sin` / `cos` / `atan2`). The test is what guards this assumption (risk below). The pytest fixture starts `$CARGO_TARGET_DIR/debug/zai-server` (built by the `cargo test` step of `make test`) as a subprocess on free ports with a temporary `ZAI_DATA_DIR`, so `make test` needs no compose-in-compose; a `make grpc-smoke` target runs the same test from the `arena` container against the `server` container.

#### 4.9.6 First-person view

- **Camera modes.** `Scene3D` gets `orbit | follow | first` (the Follow button becomes a 3-way control, persisted as `zai.camera`). First person: camera at the interpolated human position, eye height 1.6 m, yaw from the snapshot heading with shortest-arc interpolation over the decision interval (a reversal turns over 0.5 s of sim time instead of snapping), small walking bob. Characters at true scale (`bodyScale = 1`) with zombies drawn 1.75 m tall in this mode (visual only; the collision radius stays 0.3 m). The human's own body is hidden. Caught: the camera drops to 0.4 m and pitches over `FALL_MS` with a red tint; starved: fade to grey; truncated: "survived".
- **Field of view and range.** Horizontal FOV 120 degrees, the vision cone (three.js `fov` is vertical: `2 atan(tan(60 deg) / aspect)`, 88 degrees at 16:9, capped at 100 degrees on narrow windows). Range: `THREE.Fog` from 70 to 100 m and `camera.far = 105`, with radial fog distance (`fog_vertex` patched to `length(mvPosition.xyz)`): three's default fog uses view depth, which at the edges of a 120 degree view would show objects up to 200 m away. Walls are 2.4 m and the eye is at 1.6 m, so depth occlusion behind walls and closed doors matches the 2D line of sight; open doors are already rendered as floor strips.
- **Only what the human sees.** Snapshots gain `seen_zombies` and `seen_food`: indices into the frame's `zombies` and `food` arrays, from `Env::visible_zombies()` / `visible_food()`, the exact rule that fills the human observation (radius, FOV, line of sight to the center). In first person, entities not listed are hidden. Depth occlusion alone would leak bodies peeking around corners whose center is out of sight, and food behind the line of sight. An "x-ray" toggle (off by default) shows hidden zombies translucent, to understand catches. The top-down view outlines seen zombies (cheap and useful). Noise rings are not drawn in the world in first person (all noise events are the human's own; 100-200 m rings sweeping past the camera are clutter); the HUD flashes the event type and radius instead.
- **HUD.** The existing HUD (time, hunger bar, carried, outcome) plus, in first person: speed factor `max(0, 1 - 0.2 * carried)` as a percentage, seen zombie count, compass heading, own-noise flash. Inside a house the HUD shows which door is which (front/back) when visible.
- **Replays.** Frames are identical for live matches and replays, and replays re-simulate through `frames::snapshot`, so first person works on every replay (including training replays and replays recorded before M7, which gain `seen_*` on re-simulation), with seek snapping the camera (discontinuous tick, as today).
- **Size and speed.** `seen_*` adds ~10-40 bytes per snapshot. Target >= 50 fps at 1080p on the pilot MacBook (Chrome) at 20 zombies / 120 food on the 500 m map; `?fps=1` shows a frame-time overlay for the check.

#### 4.9.7 Sub-milestones

| Step | Content | Tests / runnable result | Effort |
|---|---|---|---|
| **M7.0** Protocol and codegen | `proto/zai/v1/agent.proto` (4.9.2), `build.rs` with `tonic-prost-build` + `protoc-bin-vendored`, `ZAI_GRPC_ADDR` listener, `GetInfo` from `OBS_VERSION` and the layout tables; Python deps, `make proto`, checked-in stubs and drift check; `server.Dockerfile` copies `proto/`; compose publishes `127.0.0.1:50051:50051` | `tests/grpc.rs`: `GetInfo` dims and blocks equal `HUMAN_LAYOUT` / `ZOMBIE_LAYOUT`; pytest `GetInfo` against the subprocess server; `make lint` drift check | ~1 day |
| **M7.1** Remote sides, lockstep | `Agent::Remote`, `CreateMatch`, `Play`, `RemoteSlot`, two-phase drivers, `waiting` status, version check, action validation, join / action timeouts, disconnect handling, remote match cap, `ReplayAgent::Remote`, `MatchInfo` fields, `types.ts` | `tests/grpc.rs`: remote human vs scripted zombies to the end, both remote, obs bytes vs local `Env` (4.9.5 step 1), mismatch refused, join timeout and disconnect -> `failed`, the viewer WebSocket still receives frames, replay re-simulates to its hash; existing `e2e.rs` unchanged | ~2.5 days |
| **M7.2** Python client and parity | `zai_agent` (`client`, `compat`, `policies`, `play`), `make play`; v1 checkpoints through the adapter; throughput measurement | `test_grpc_parity.py` (4.9.5 step 2-3); `make play` with two checkpoints on the pilot; throughput in `docs/reports/grpc_throughput.md` | ~2 days |
| **M7.3** Realtime, exposure, arena container | Realtime deadlines, repeat-last-movement, `late_actions`; `ZAI_AGENT_TOKEN` interceptor; `compose.tls.yaml` gRPC site (`reverse_proxy h2c://server:50051`, `tls internal`), client `--tls-root`; `arena` compose service; `arena.showcase`; `make showcase`, `make grpc-smoke`; `docs/GPU_SERVER.md` tunnel `-L 50051:localhost:50051` | `tests/grpc.rs`: a client that skips every 10th tick at x16 gets repeated movement, `late_actions` counted, replay exact; token required when set; pytest through Caddy with the local root certificate (compose smoke only) | ~1.5 days |
| **M7.4** First-person view | `seen_zombies` / `seen_food` in `frames.rs` and `types.ts`; `Scene3D` camera modes, radial fog, FOV, visibility filter, x-ray toggle, HUD additions, death effects; seen outline in `topdown.ts` | Rust: `seen_*` equal `visible_*` on arranged states, and their count equals the valid rows of the human obs zombie block when <= 32; `npm run typecheck`; vitest for the pure helpers (horizontal-to-vertical FOV, shortest-arc yaw, visibility filter); manual checklist on live, replay, seek, death, inside a house | ~2.5 days |
| **M7.5** Acceptance and docs | Run 4.9.8 on the pilot and on the GPU server's CPU next to a league; `CLAUDE.md` commands; section 9 row | Checklist of 4.9.8 | ~0.5 day |

Total ~10 days of development, no GPU time.

#### 4.9.8 Acceptance criteria for M7

1. `make test` and `make lint` pass, including `tests/grpc.rs`, the Python gRPC tests, the stub drift check and the web type check and helper tests; M6 tests are unchanged.
2. With `make up` and `make play ARGS="--human /checkpoints/human/<run>/latest.pt --zombies /checkpoints/zombie/<run>/latest.pt --speed 4"` the `arena` container (CPU) creates a live match with both sides remote; it is visible in the viewer, runs to the end, and its replay names both agents and re-simulates to its final hash. The same works in realtime mode at x16.
3. Parity (4.9.5) passes on `s0_small`, S0 and the defaults: per-tick obs, mask and state hashes and rewards bit-equal to `zai_sim.Env` on the same seed and actions; deterministic actions equal to the in-process policy's; version and dimension mismatches refused before the first observation.
4. A v1 checkpoint (`human-s0-gpu1`) plays a live match over gRPC through the adapter (the server refuses it as ONNX).
5. `arena.showcase` follows a running league's pool and switches to new snapshots without a restart of the server or the viewer.
6. The 3D view's first-person mode renders from the human's position and heading, live and in replays (with seek), shows only `seen_*` entities (x-ray off), and reaches the frame-rate target of 4.9.6.
7. Measured lockstep throughput is reported; the decision of E11 is confirmed or revisited with the number.

#### 4.9.9 Risks

- **Cross-build float determinism:** the server binary and the wheel are different builds. Same rustc, arch and glibc keep them bit-equal; a change of base image (for example musl/alpine for the server) or `target-cpu=native` on one side would break parity, and the parity test is the detector. Mitigation: keep both images on `rust:1.88-bookworm` / bookworm runtimes and never set target-cpu flags.
- **M6 changes a layout mid-M7 (v3):** the protocol carries version and dims, the parity test uses randomly initialized actors built from the layout, so only the M6 ONNX fixtures need regeneration (an M6 task). Old checkpoints play over gRPC only through an adapter, if M6 writes one.
- **Merge conflicts with M6:** the overlap is small (`Cargo.lock`, `pyproject.toml`, `compose.yaml`, `Makefile`, `web/src/types.ts`, `CLAUDE.md`); M7 does not touch `zai_rl/`, `obs.rs` or `arena/league.py`. Branch decision E13.
- **Protobuf gencode/runtime skew** in Python: pin `grpcio-tools` and `protobuf` together; the drift check regenerates with the pinned tools.
- **Wide FOV comfort:** 120 degrees on a flat screen distorts the edges; it is the honest view of what the policy sees. A 90 degree comfort toggle is a later cosmetic if needed.
- **Exposure:** the HTTP API on 8080 is unauthenticated today; gRPC is stricter by default (localhost binding plus an optional token). A shared token for both is a later decision.
- **Browsers cannot speak raw gRPC:** a browser-based player would need `tonic-web` or a WebSocket bridge; not planned in M7.

#### 4.9.10 Decisions

| # | Decision | Options | Recommendation |
|---|---|---|---|
| E1 | Role of gRPC | (a) a `remote` side type for external processes (PyTorch checkpoints incl. pool snapshots and v1 via adapter, other languages); in-process ONNX stays the default for viewer matches and the New match form; (b) replace in-process ONNX with gRPC agents (viewer matches then need an agent container); (c) also use gRPC for training or evaluation throughput | (a) |
| E2 | Rust gRPC stack and codegen | (a) `tonic` 0.14 + `prost`, `build.rs` with `tonic-prost-build`, `protoc` from `protoc-bin-vendored`; (b) same with checked-in generated Rust (no build-time protoc, drift risk); (c) system `protoc` from apt in the dev and server images | (a) |
| E3 | gRPC port | (a) separate listener `ZAI_GRPC_ADDR` (50051) in the same process, as planned in section 6; (b) multiplex on 8080 by content type | (a) |
| E4 | Python client and stubs | (a) `grpcio` + `protobuf`, stubs generated by `grpcio-tools` in the dev container (`make proto`), checked in under `zai_agent/proto/`, drift check in `make lint`; (b) generated during image builds and `ci-py-develop` (not checked in); (c) `betterproto` / `grpclib` | (a) |
| E5 | Stream granularity | (a) one bidi `Play` stream per (match, side), one process may hold both; (b) one stream per match driving both sides; (c) one stream multiplexing many matches (batched remote evaluation) | (a); (c) only if a remote batched evaluator is ever needed |
| E6 | Match modes and timeouts | (a) lockstep by default for remote sides (`speed` caps the rate, 0 = unthrottled), opt-in realtime with deadline `decision_dt / speed` and repeat-last-movement on a miss; join timeout 60 s, lockstep action timeout 30 s; (b) realtime only; (c) lockstep only | (a) |
| E7 | Remote disconnect | (a) match `failed`, unfinished episode discarded, other side gets `MatchEnd`; (b) the scripted bot takes over the side; (c) reconnect with a resume token | (a) |
| E8 | Where actions are sampled | (a) client-side, the server applies range-checked indices; (b) client sends logits, the server masks and samples as in `policy.rs` | (a) |
| E9 | Parity test design | (a) Rust tonic test vs local `Env` plus the Python end-to-end test of 4.9.5 (per-tick obs/mask/state hashes, rewards, deterministic actions vs the in-process policy, replay re-simulation); (b) server-computed obs hashes compared with in-process hashes only; (c) outcome statistics only | (a) |
| E10 | Exposure and auth of 50051 | (a) published on `127.0.0.1` only (SSH tunnel), plaintext inside the compose network, optional bearer token `ZAI_AGENT_TOKEN` (required when set), TLS only through a Caddy site in `compose.tls.yaml` (`h2c` upstream), remote match cap 8; (b) published on all interfaces in plaintext like 8080; (c) mutual TLS | (a) |
| E11 | Elo cross-play placement (revisits D7) | (a) Elo cross-play stays in-process in the trainer container (D7 a unchanged); the new CPU `arena` container only runs gRPC play and showcase matches; (b) move the in-process Elo arena into the CPU container (competes with the league's 17 simulation threads); (c) Elo over gRPC (30-90 min per snapshot pair instead of 2-4 min) | (a) |
| E12 | First-person view | (a) mode of the existing `Scene3D`: horizontal FOV 120 degrees, radial fog 70-100 m, only `seen_*` entities (new per-snapshot indices from `visible_zombies` / `visible_food`), x-ray toggle off by default, own noise in the HUD; (b) same camera, all entities rendered, relying on depth occlusion, fog and frustum (approximate, leaks around corners); (c) 90 degree FOV for comfort | (a) |
| E13 | Branch | (a) `m7` from the current `m6` (needs layout v2 and the stats), merging `m6` into `m7` as M6 progresses; M7 merges to `main` with or after M6; (b) `m7` from `main` | (a) |

### 4.10 Definition of done and operating rules

Status: accepted by the user on 2026-12-02. This section says when the project's goal (emergent tactics on both sides) counts as reached, how a curriculum stage is passed, what may be changed without asking the user, and when to stop and ask. It supersedes the Elo-gain and probe conditions of the gates in 4.8.1, and S2 as the evaluation target of 4.5 and 4.8.8. Values marked [assumption] are working values that were not measured or decided; changing them is covered by 4.10.5.

#### 4.10.1 Verdict map

- **Map:** stage S1 (`configs/env/s1.yaml`: 300 m, 6 houses, 45 food, 75 m spawn, 10 min cap, zombie counts 8/12/16), with every shaping coefficient at 0. The user set the verdict map at 200-300 m because the 500 m PRD map is too large; S2 (500 m, 20 zombies, 20 min cap) is no longer the target of the definition of done, and running it is optional (M8).
- **Shaping:** reward coefficients do not change what a frozen policy does at evaluation, so "shaping at 0" binds the training of the judged snapshots: they must come from an S1 phase with `human_food_shaping`, `zombie_distance_shaping` and `zombie_surround_shaping` at 0 for at least the last 100 M env steps [assumption, the value of the former S1 -> S2 gate row]. The reason is that the surround term pays for the geometry Z1 measures (4.8.9, change 3 of short3). The verdict evaluation uses the same zero-shaping config (to build, 4.10.8).
- **Evaluation size** [assumption]: 1024 episodes per matchup on fixed seeds, split evenly over the counts 8/12/16 (one standard error is about 1.6 pts at p = 0.5, a 95% half-width about 3 pts); 4096 per arm for H3, whose 3 pt threshold is below what 1024 can resolve. Thresholds on a difference apply to the point estimate, and the 95% interval of the difference must exclude 0.
- **Seeds:** the final verdict needs 2 training seeds, and both must pass.
- **Milestones:** the same checklist is computed and reported at the end of every stage on that stage's map. Only the S1 result is the verdict.

**Revised by the user on 2026-12-02, after watching replays on the 300 m map:** the verdict map is the 100 x 100 m game with 4 houses, 50 food, 8/12/16 zombies in training (12 by default), 5 min episodes and a 35 m spawn distance [the last two chosen with the map, not asked]. It is now the default of `Config`, of `configs/env/default.yaml` and of `ZAI_PRD.md`, and `configs/env/s1.yaml` / `s1_noshaping.yaml` describe it, so "S1" in this section means this map wherever 300 m is mentioned. The curriculum is s0_small (75 m) -> S1 (100 m) -> S1 without shaping; S0 (150 m) left it, being larger than the verdict map. The measurements made on the 300 m S1 (memory, `docs/reports/stage_baselines_2026-12-02.md`) are superseded; the new S1 has the same number of zombie agents, so the memory result carries over.

#### 4.10.2 Definition of done

Done means: all four strength criteria, the tactic criteria for both sides, and the human judgement, on the verdict map, for both seeds. The strength criteria are named ST1-ST4 (the draft called them S1-S4, which collides with the stage names).

**(a) Strength**

| # | Criterion | Metric and where it is measured | Threshold | Instrumentation |
|---|---|---|---|---|
| ST1 | Each side beats the scripted opponent | `anchor/survived`, `anchor/caught` on the verdict map, baselines `b_*` from scripted vs scripted on the same seeds | Human: survived >= `b_survived` + 10 pts. Zombies: caught >= max(3 * `b_caught`, `b_caught` + 15 pts) with the Wilson lower bound above the baseline's upper bound (the S0 / S1 gate rule of 4.8.1) | Exists (trainer anchors, arena); the verdict config does not. The S1 baselines at 0.8 m/s with the spawn noise have not been measured |
| ST2 | The final snapshot beats its stage starter | Arena cross-play (`crossplay.jsonl`): each side's final snapshot and its S1 starter against the last 3 opponent snapshots | Final >= starter + 5 pts of score | Exists |
| ST3 | Not exploitable | Exploitability probe gap (4.8.6, `probes.jsonl`, `probe/<side>_gap`), both sides | <= 20 pts (accepted value, 4.8.1) | Exists; cannot run next to the league on the 12 GB card, see 4.10.3 |
| ST4 | Learned vs learned is a contest | Final human vs final zombies: `s_z = caught + 0.5 * starved`, and the starved share | `s_z` in [0.25, 0.75]; starved <= 25% [assumption] | Exists |

**(b) Tactics.** A side passes with at least 2 of its 3 criteria (Z1-Z3 for the zombies, H1-H3 for the human). Unless a row gives its own threshold, the comparison is against the reference pair on the same seeds, in the stated direction, with non-overlapping 95% intervals. The reference (approved by the user on 2026-12-02, replacing scripted vs scripted, which changes both sides at once and whose human circles in 65% of its episodes) is the scripted bot of the judged side against the same learned opponent: scripted zombies against the final human for Z1-Z3, the scripted human against the final zombies for H1 (`arena.trajectory` pairs `ref_zombie` and `ref_human`). Measured in learned-vs-learned matches of the final snapshots.

| # | Criterion | Metric | Comparison | Instrumentation |
|---|---|---|---|---|
| Z1 | Encirclement | `zombie/encircled_fraction` and `zombie/catch_sectors` (`arena.tactics`) | Both above scripted | Exists. Not met on `s0_small` in short9 (0.15 -> 0.14) |
| Z2 | Spread search | `zombie/quiet_dispersion_m` | Above scripted | Exists (27 -> 33 m in short9) |
| Z3 | Noise response and door coverage | The P2 zombie metrics of 4.8.6: fraction of hearers that close >= 5 m on the source within 10 s; fraction of the human's time in a house with both doors covered within 10 m | Noise response at or above an absolute floor (approved 2026-12-02 instead of "above scripted": the scripted zombie walks straight at the noise, 0.92 of a 1.0 ceiling, which a team that also spreads cannot beat); door coverage above the reference. The floor's value (the architect proposed 0.6) is set by the user after the first S1 measurement | `noise_response` and `doors_covered` of `arena.trajectory` |
| Z4 | Team play (reported, not one of the three) [assumption] | Mixed-team ablation: caught by a fully learned team vs the same count with half of the zombies scripted, against the final human | Learned team >= mixed team + 5 pts | Must be built (approved) |
| H1 | Noise discipline | Distance to the nearest zombie when the human picks food up, `pickup_zombie_dist_m` of `arena.trajectory` (approved 2026-12-02 instead of `human/risky_pickup_fraction`, which is about 1.0 by construction when the pickup noise radius equals the map size) | Above the reference by a margin the user sets after the first S1 measurement (the architect proposed 5 m) | Exists |
| H2 | Food management | `human/mean_carried`, `human/heavy_fraction`, starved share | `mean_carried` <= 1, `heavy_fraction` < 2%, starved <= 25% [assumption] | Exists (`mean_carried` 0.27 today) |
| H3 | Doors and houses matter | Survival of the final human against the final zombies with and without the close-door action masked at evaluation, same seeds | Survival drops >= 3 pts with the mask | Forced-mask evaluation must be built (approved) |

H3 is a real criterion and cannot be waived or dropped from the count: the user has seen encirclements in replays from which the human escaped by closing a door. `human/defensive_closes_per_episode` and `human/inside_fraction` are reported next to it as context.

**(c) Trajectory analysis and human judgement** (revised by the user on 2026-12-02, replacing "the user watches 10 replays at each stage end"). The two questions a person would answer by watching, do the zombies approach from several directions or cut off escape routes, and does anything look like an exploit, are measured by a script that re-simulates episodes and reads every agent's position over time (to build, 4.10.8 item 7): (1) encirclement over the whole chase, not only at the catch (occupied sectors around the human within a radius, the largest free angle over time, the human inside the zombies' polygon before a catch), (2) escape-route cut-off (share of the human's escape directions a zombie can intercept given the speeds, zombies at the doors of the human's house, zombies heading to where the human is going), (3) the human's side (escaping through the gap of an encirclement, doors closed with zombies near and whether the human then got away), each compared with the scripted bots and with the start of the episode, since zombies that spawn spread out already come "from several sides"; (4) flags for known degenerate patterns (a human standing or circling in a corner, idle or stacked zombies, doors toggled in a row, episodes that always end the same way in the same place, a human no zombie can reach). The stage report lists the flagged episodes and the user watches only those; the user watches replays unprompted only for the final verdict, which needs "yes" on the first question and "no" on the second [assumption: what a "no" on the first question means was never specified]. The limits are known: the metrics measure geometry, not intent, and an exploit nobody anticipated is not in the flag list.

#### 4.10.3 Stage gates

A gate `G(stage)` keeps the anchor, balance and no-forgetting conditions of 4.8.1 with their thresholds, the minimum / maximum budgets, and the rule that a gate failing at its maximum budget stops the league. The Elo row (+100 over the stage starter) and the way the probe row is applied are replaced by:

1. **No regression:** each side's latest snapshot is not below its stage starter head-to-head, i.e. >= starter - 3 pts of score against the last 3 opponent snapshots.
2. **Progress or convergence**, per side:
   - progress: >= +5 pts over the starter against the same opponents, or +50 Elo with non-overlapping bootstrap intervals; or
   - convergence: three consecutive snapshots (30 M env steps) whose scores against those opponents stay within noise (inside each other's 95% intervals [assumption]).
3. **Convergence only counts with a probe gap <= 20 pts** on that side. A side that passes by progress does not need a probe at intermediate gates; ST3 always needs both probes.
4. **Probes run sequentially.** When a gate check has every other condition green and a probe is needed, the trainer checkpoints and exits, both probes run alone on the GPU, and the league resumes with `--resume .../league.pt`. Cost: about 1 GPU hour per check [assumption, not measured on the RTX 3060; 4.8.1 measured ~20 min per side on the P100]. This revises decision D6 (4.8.11): the periodic probe every 200 M steps stays off while the league and a probe do not fit the card together.

`league-m6-stage1` and every later stage are judged under this rule.

Confirmed by the user on 2026-12-02: the gate still needs two consecutive green evaluations (`GateSpec.consecutive = 2`, kept from 4.8.1). A stage is advanced without waiting for the user once both seeds of the stage agree (4.10.6), with a notification; the user is awaited only when the seeds disagree. `ZAI_PRD.md` now describes the S1 game (300 m, 6 houses, 45 food, 8/12/16 zombies); the `Config` defaults in code are still the original 500 m values.

#### 4.10.4 Autonomy boundary

**Free, without consulting the user** (stated in the run report with the reason):
- optimizer and PPO / MAPPO hyperparameters, entropy schedules, network width;
- PFSP, pool, guard and group-share settings;
- coefficients of existing shaping terms, including turning them off;
- run length, evaluation sizes, new metrics and ablation tooling;
- zombie counts of intermediate stages, within the accepted sets.

**Always the user's decision:**
- any PRD or game-rule constant;
- what an agent may perceive, including zombie-to-zombie messages and any observation layout bump;
- new reward terms that pay for a behaviour the definition of done measures;
- changes to this section, to the gates' thresholds, or to the accepted decisions of 4.8.11 and 4.9.10;
- adding, removing or redefining curriculum stages, and the verdict evaluation spec of 4.10.1;
- deleting checkpoints or published data.

#### 4.10.5 Budget and interruption

GPU time is not limited, and no run needs a time budget approved. The user asks for an interruption when the machine is needed; the run is then stopped with its state saved (`league.pt`, pool, learner checkpoints) so that `--resume` continues it, and the stop is noted in the run report with the env step reached. The stage budgets in env steps (4.8.1) stay, because the gates depend on them.

#### 4.10.6 Replication

A second training seed is required when a verdict passes a gate or changes a default; when the effect is under 6 pts or the Elo intervals overlap; or when the result reverses an earlier verdict. A clear no-go does not need one. The final verdict always uses 2 seeds (4.10.1).

#### 4.10.7 When to call the user

- a stage gate passes, or fails at its maximum budget;
- three no-go runs in a row on the same hypothesis;
- a game-rule or perception change is proposed (4.10.4);
- two seeds disagree;
- a criterion looks unreachable by design;
- replays show an exploit;
- the verdict map does not fit the GPU.

#### 4.10.8 To build

The order follows what the next gate needs. Built on 2026-12-02: items 1 and 2 (`gates.py` with `needs_probe`, `probe_exit` and status 76 in `train_league.py`, the probe-and-resume loop in `scripts/experiment.sh`, SIGTERM save-and-exit with status 75) item 7 (`python/arena/trajectory.py`, in the run report), items 5 and 6 (`python/arena/ablations.py`: `MixedTeam`, `NoDoors`), item 4 as trajectory metrics instead of Rust counters (`noise_response`: approach of the zombies in earshot to a pickup or door-close source within 10 s; `doors_covered`), and of item 3 the zero-shaping config and stage (`configs/env/s1_noshaping.yaml`, stage `s1_verdict` of `league_m6_gpu.yaml`, a hard switch instead of an anneal). Measured: the S1 stage with 8/12/16 zombies in 768 matches peaks at 5.65 GB of allocated GPU memory and runs ~6.7 k env steps/s on the RTX 3060 (the s0_small stage: 6.4 GB, ~8.3 k), so the verdict map fits the card; scripted baselines of every stage under the current rules are in `docs/reports/stage_baselines_2026-12-02.md`. Still to build: the arena entry that produces the 4.10.2 checklist as one report.

1. **Gate change:** `python/zai_rl/league/gates.py` (`GateSpec`, `GateTracker`) and the `gate:` blocks of `configs/train/league_m6_gpu.yaml` (`elo_gain: 100`, `probe_gap_max`) implement 4.10.3 instead of the +100 Elo row, with `gate/*` margins for the new conditions.
2. **Sequential-probe orchestration:** a small script that waits for the trainer's checkpoint-and-exit at a gate check, runs both probes (`arena.probe`), and restarts the league with `--resume`. The same checkpoint-and-exit path serves the interruptions of 4.10.5.
3. **S1 verdict evaluation:** a zero-shaping S1 env config, the anneal or switch to it inside the S1 stage (the S1 shaping anneal of 4.8.1 is not implemented), and an arena entry that produces the 4.10.2 checklist as a report (1024 episodes, 4096 for H3).
4. **Z3 metrics:** the P2 noise-response and door-coverage counters of 4.8.6, one Rust rule test each.
5. **Z4 mixed-team ablation:** evaluation in which half of the zombies of a team act from the scripted bot.
6. **H3 door-mask evaluation:** an evaluation option that masks the human's close-door action.
7. **Trajectory analyzer:** the script of 4.10.2 (c): re-simulates evaluation episodes (or recorded replays), computes the encirclement, cut-off and escape metrics over time and the degenerate-pattern flags, and adds them and the list of flagged episodes to the run report.

---

## 5. Communication protocols and data flow

### 5.1 Training loop (in-process)

```python
venv = zai_sim.VecEnv(config, num_envs=1024, seed=0, num_threads=20)  # P100 server: 24 cores, 4 left for the trainer process and OS
obs = venv.reset()
# obs: human_obs [E, 584] f32, human_mask [E, 20] bool,
#      zombie_obs [E, N, 252] f32, zombie_valid [E, N] bool,
#      state [E, 1144] f32
obs, rew, term, trunc, info = venv.step(human_actions,   # [E, 2] i64
                                        zombie_actions)  # [E, N] i64
```

- Environments are partitioned into groups with a fixed `N` (zombie count) per group, so tensors are dense per group without ragged indexing; groups are concatenated for inference with padding to `N_max` and a validity mask.
- `step()` releases the GIL, runs `rayon` over envs, writes into preallocated buffers exposed as NumPy views; the trainer pins them and copies to GPU once per step (~3 MB at E=1024, N=10).

Throughput estimate (to be validated in M1 with a `criterion` benchmark):

| Option | Estimated env steps/s | Notes |
|---|---|---|
| In-process Rust `VecEnv` (recommended) | raw sim ~250-300 k on 16 cores (~40-60 us per env decision step incl. 5 ticks and obs encoding; **measured in M1: 9.2 us per decision step with all observations, ~108 k steps/s per core on Apple Silicon, 1.7 us without observations**); end-to-end with inference and PPO updates ~50-100 k | Per decision step and env: ~64 human rays + 16 rays x N zombies against ~20 culled segments each, ~5 k segment tests |
| Remote, batched gRPC (one message per team per step for all envs) | ~20-50 k | ~12 KB of observations per env step, ~12 MB per batch at E=1024; protobuf serialization dominates |
| Remote, per-env WebSocket/gRPC lockstep | ~1-3 k per connection | Round-trip latency (0.3-1 ms) per step kills throughput |
| Python simulation (NumPy, vectorized) | ~10-30 k | Ray casting and door logic are awkward to vectorize |

### 5.2 Live matches and viewer

```mermaid
sequenceDiagram
  participant A as arena / zai_agent (human client)
  participant Z as arena / zai_agent (zombie client)
  participant S as zai-server
  participant B as Browser
  A->>S: Control(stream) Join{match_id, team=HUMAN}
  Z->>S: Control(stream) Join{match_id, team=ZOMBIES}
  B->>S: WS /ws/match/{id}
  S-->>B: MapInit (houses, doors, food, config)
  loop every decision tick (0.5 s sim time)
    S-->>A: ObservationBatch{tick, agents[1]}
    S-->>Z: ObservationBatch{tick, agents[N]}
    A->>S: ActionBatch{tick, actions}
    Z->>S: ActionBatch{tick, actions}
    S-->>B: Snapshot (10 Hz) + events
  end
  S-->>A: EpisodeEnd{outcome}
  S-->>Z: EpisodeEnd{outcome}
```

**gRPC agent API** (`proto/zai/v1/agent.proto`, sketch; superseded by the M7 plan, sections 4.9.2-4.9.3):

```proto
service AgentService {
  rpc Control(stream AgentMessage) returns (stream ServerMessage);
  rpc ListMatches(ListMatchesRequest) returns (ListMatchesResponse);
}
message AgentMessage {
  oneof msg { Join join = 1; ActionBatch actions = 2; }
}
message ActionBatch { uint64 tick = 1; repeated AgentAction actions = 2; }
message AgentAction { uint32 agent_id = 1; repeated int32 action = 2; }
message ServerMessage {
  oneof msg { ObservationBatch obs = 1; EpisodeEnd end = 2; }
}
message ObservationBatch {
  uint64 tick = 1;
  uint32 obs_dim = 2;
  repeated uint32 agent_ids = 3;
  bytes obs = 4;            // little-endian f32, [len(agent_ids), obs_dim]
  bytes action_mask = 5;    // packed bools, may be empty
  repeated float reward = 6;
}
```

Observations are raw `f32` bytes produced by the same Rust encoder as training, so there is no schema drift. Match modes: `lockstep` (server waits for both teams; used for evaluation, runs as fast as clients answer) and `realtime` (configurable speed x1-x16; if actions miss a 200 ms deadline the previous action is repeated).

**As implemented in M3** (differences from the sketch below): live server matches are played by bots ported to Rust (`zai_sim::bots`, behaviorally similar to the Python bots, used only for server matches and demos) until the gRPC agent API lands in M7; one `snapshot` frame is sent per decision step (2 Hz sim time, i.e. 32 frames/s at x16) and the browser interpolates positions between them instead of 10 Hz frames; snapshots carry the full list of active food (about 1-2 KB per frame at 20 zombies / 120 food) instead of diffs; speed is x0.25-x16 or 0 for unthrottled (tests, evaluation); replays are JSON files `data/replays/{match}-e{episode}.json` with the action log and the final `state_hash`, re-simulated for playback and seek. HTTP API: `GET/POST /api/matches`, `GET /api/matches/{id}`, `POST /api/matches/{id}/control` (`speed`, `paused`, `stop`, `auto_restart`), `GET /api/replays`, `GET /api/replays/{id}`, `GET/POST /api/metrics`, `GET /api/runs`, `GET /api/metrics/stream` (SSE), `GET /api/config/default`, WebSockets `/ws/match/{id}` and `/ws/replay/{id}` (JSON commands `speed`, `pause`, `play`, `seek`).

**Viewer WebSocket** (`/ws/match/{id}`, MessagePack):
- `MapInit` once: map size, houses (pos, rotation, door segments), food positions, config.
- `Snapshot` at 10 Hz: `tick`, human `{x, y, heading, carried, hunger}`, zombies `[[id, x, y, heading]]`, `door_states` bitset (20 bits), food removed since last snapshot, noise events since last snapshot `[[type, x, y, radius]]`. Under 1 KB per frame at 10 zombies.
- Views: top-down (PixiJS: houses, doors, food, entities, vision circle, noise rings, zombie hearing radii on hover) and 3D first-person (Three.js: extruded houses from the same segments, billboard zombies, camera at the human position/heading, fog at 100 m to match vision).
- Replays: every server match is stored as `(config, seed, action log)` (tens of KB); the server re-simulates them deterministically for playback and scrubbing.

### 5.3 Metrics

- Trainer and arena push scalars every iteration/evaluation: `POST /api/metrics` with `{run_id, model: "human"|"zombie"|"arena", step, wall_time, scalars: {...}}`. The server stores them in SQLite (`/data/metrics.db`).
- Viewer reads history with `GET /api/metrics?run_id&model&keys&since` and live updates with SSE `/api/metrics/stream`; charts with uPlot (reward, episode length, losses, entropy, KL, Elo, tactic metrics).
- The trainer also writes TensorBoard event files to `/runs` for deep debugging (optional `tensorboard` compose service). W&B is an optional sink, off by default.
- Training environments never stream state to the viewer; only server matches do.

---

## 6. Infrastructure and containers

| Service | Image | Notes |
|---|---|---|
| `server` | multi-stage: `rust:<pinned>-bookworm` builds `zai-server`; `node:<pinned>-slim` builds `web/`; runtime `debian:bookworm-slim` | Ports 8080 (HTTP/WS/SSE), 50051 (gRPC). Volume `data`. |
| `trainer` | multi-stage: Rust builder runs `maturin build --release` to produce the `zai_sim` wheel; runtime `python:3.12-slim-bookworm` + `torch==2.8.0` from the PyTorch index selected by the `TORCH_INDEX` build arg (`cpu` for the pilot, `cu126` for the P100 server; the official `pytorch/pytorch` images are amd64-only, which would force emulation on the Apple Silicon pilot machine) + wheel + `python/` via `uv` | GPU through `compose.gpu.yaml` (`deploy.resources.reservations.devices: [{driver: nvidia, count: all, capabilities: [gpu]}]`). `shm_size: 8gb`, `cpus` set to the host core count. Volumes `checkpoints`, `runs`. |
| `arena` | same Python image as trainer, CPU-only by default | Reads `checkpoints`, talks to `server` over gRPC, posts metrics. |
| `tensorboard` (optional profile) | trainer image | Port 6006, reads `runs`. |
| `dev` | toolchain image (Rust, Python, Node) | `make test`, `make bench`, `make lint` run inside it; nothing installed on the host. |

- Host prerequisites: Docker (with Compose v2). For GPU training additionally a Linux host with the NVIDIA driver and the NVIDIA Container Toolkit; these cannot live inside a container. Without them, `docker compose up` runs everything CPU-only (useful for development and viewer work).
- Where the GPU helps: batched policy inference (11 k agent observations per step at E=1024, N=10) and PPO/MAPPO updates over ~1.4 M transitions per iteration. Where it does not: the simulation, which is CPU-bound; scaling is by CPU cores and `num_envs`. With these small networks a single mid-range GPU will be underutilized; the CPU core count is the main purchase/allocation decision.
- Target GPU: NVIDIA Tesla P100 (Pascal, compute capability 6.0, 16 GB HBM2, no Tensor Cores, no bf16). Consequences: train in FP32 (no bf16 autocast; FP16 AMP gives little benefit for these small MLP/GRU networks); 16 GB is ample for the planned batch sizes. Recent CUDA toolchains are dropping Pascal (CUDA 13 removes it, and some newer PyTorch CUDA wheels no longer ship `sm_60` kernels), so the trainer image must pin a PyTorch build whose CUDA wheels still include `sm_60` (e.g. a `cu126` build) and the host driver must support that CUDA version. Verify in M0 with `torch.cuda.get_arch_list()` containing `sm_60` inside the container.
- Target server sizing (24 CPU cores, 64 GB RAM): `num_threads=20` for the simulation, `num_envs=1024` as the starting point (try 2048 if the GPU update step, not the simulation, dominates iteration time). A 128-step rollout at E=1024, N=20 (the default zombie count) holds ~6.8 k floats per env step (human obs 584 + 20 x 252 zombie obs + 1144 critic state), about 3.5 GB in FP32; E=2048 is ~7.1 GB. Both fit comfortably in 64 GB host RAM and 16 GB GPU memory; keep `shm_size: 8gb`.
- Pilot: the same images run CPU-only on macOS (no GPU override), with `num_envs` 128-256 and stages S0/S1 only. The PyTorch pin above also has CPU wheels, so the pilot and the P100 server use the same versions.
- If the CPU simulation becomes the bottleneck later, the fallback is a GPU simulation (JAX or NVIDIA Warp) of the same rules, validated against the Rust core with replay hash tests. Not planned initially.

---

## 7. PRD ambiguities and recommended defaults

| # | Ambiguity | Recommended default |
|---|---|---|
| 1 | Human vision radius | **Resolved:** 100 m. Default: 360 degrees, occluded by walls/closed doors. |
| 2 | Food speed penalty | **Resolved:** linear on base speed, zero at 5+ packages. |
| 3 | How eating works | Automatic consumption from inventory when the 90 s timer expires; starvation if inventory is 0. |
| 4 | Food pickup automatic or explicit | Explicit `pickup` action within 1.5 m (makes the noise a decision, avoids the 5-package freeze trap). |
| 5 | Food respawn | **Resolved:** on. Each picked package respawns at a random position after `food_respawn_interval_s` (default 60 s, tunable in M2). |
| 6 | Initial human state and spawn | Hunger 90 s, inventory 0, at least 150 m from every zombie. |
| 7 | Noise radius vs 300 m hearing radius | Heard iff distance <= `min(event_radius, 300)`; walls do not attenuate; exact source position. |
| 8 | Walking noise frequency | One event per decision step (0.5 s) with movement. |
| 9 | What zombies perceive besides noise | Static map layout (houses and door positions, not door state), 10 m proximity rays, 8 nearest peers within 50 m. **Resolved:** option (b). |
| 10 | Zombie communication | None by default; learned local message as an ablation. |
| 11 | Door initial state, opening, blocking | Both open at start; human closes within 2 m; cannot close if the doorway is occupied; doors are never opened directly (only by closing the twin). |
| 12 | House size and "uniform" placement | 12 x 8 m; stratified 5 x 2 grid with +/-30 m jitter and random 90 degree rotation. |
| 13 | Zombie-zombie collisions | Soft push, no hard blocking. |
| 14 | Map boundary | Solid. |
| 15 | Episode length | 20 min cap as truncation for training. **Resolved:** reaching the cap counts as a human win in evaluation. |
| 16 | Starvation outcome for zombies | Not a zombie win (no reward), draw in Elo. |
| 17 | "Models communicate with the game server" | Training runs the same Rust core in-process (throughput); evaluation and live matches use the server's gRPC agent API. **Resolved:** accepted. |
| 18 | "Trainers" plural | One trainer container hosting two independent learners (separate nets, optimizers, checkpoints, metrics). |
| 19 | Human action set | Move (16 directions or stay), pickup, close door. No running, no drop, no attack. |
| 20 | Zombie count variable | `ZAI_ZOMBIE_COUNT` (default 20) for evaluation/live matches; training samples a range around it. `ZAI_FOOD_COUNT` default 120. **Resolved after the M2 sweep (was 10 / 40).** |

---

## 8. Risks and open questions

1. **Game balance with PRD numbers (highest risk).** Zombies walked 0.5 m/s in the original PRD (now 0.7 m/s): crossing the 500 m map took ~17 min (now ~12 min). The loudest event is 200 m (door), pickups are 100 m, walking 10 m. With 10 zombies and 40 food (one package per ~6250 m^2, mean spacing ~80 m), a careful human may rarely be heard and zombies may almost never catch it, giving them no learning signal. Conversely, with few food packages, starvation dominates and the human's outcome barely depends on zombies. Mitigation: a balance sweep with scripted bots (M2) over zombie count (5-50) and food count (20-120) before RL; pick defaults where scripted zombies catch the scripted human in 20-60% of episodes. The curriculum gives early signal on small maps.
   **M2 result at the original 0.5 m/s (`docs/reports/balance_sweep_zombie_0.5mps.md`, 64 episodes per cell, zombies 5-64 x food 20-120, respawn 60 s): scripted zombies caught the scripted human in 0-1.6% of episodes in every cell; outcomes are decided by starvation (survival to the 20 min cap rises with food, from ~0-5% at 20 food to ~80% at 120 food with 5 zombies; more zombies mean more fleeing and more starvation). The same holds on the S0 map (0% caught). Catching works mechanically (scripted zombies catch a noisy random human spawned nearby in ~17% of episodes vs ~2% for random zombies), so the cause is the 2:1 speed ratio plus the 10 m walking noise: a human that flees at sight cannot be run down, only ambushed. No zombie/food count inside the allowed levers reaches the 20-60% target; settling this needs a decision on the PRD constants or the curriculum (open question below).**
   **Re-run at 0.7 m/s (`docs/reports/balance_sweep_reserve{1,2}.md`; scripted human keeping 1 or 2 spare packages): still 0-3% caught in every cell. A quick lever check (10/20 zombies, 80 food) with zombie speed 0.9 m/s and walking noise 25-50 m also stayed at 0-3% caught; stronger zombies only raise starvation, because the scripted human flees at sight and stops foraging. Conclusions: (1) the scripted zombies (chase the last noise) are too weak to measure catchability, since catching a faster human with 360-degree 100 m vision needs ambush or encirclement, which only learned zombies can show; (2) zombie pressure is currently converted into human starvation, which gives zombies no reward (section 3.8). Superseded by the 120-degree decision below. Previously proposed: keep 10 zombies / 40 food, evaluate catch rate with learned zombies in M5 (with S0-S1 shaping), and revisit whether starvation under pressure should reward zombies if the M5 catch rate stays near zero.**
   **Experiment, 45-degree human field of view (`docs/reports/balance_sweep_fov45.md`, zombies 0.7 m/s, reserve 2): catches finally appear and grow with zombie count and food (up to 11-13% at 35-50 zombies and 20% at 64 zombies / 120 food), but starvation becomes dominant (75-100% in every cell; survival to the cap at most 20%), because the scripted human finds far less food and has no "look around" action (heading only changes by moving). Not adopted; the PRD keeps 360-degree vision unless the user decides otherwise.**
   **Experiment, 120-degree field of view (`docs/reports/balance_sweep_fov120.md`, same settings): a middle ground. Catches of 6-12.5% appear already at 10-20 zombies with 80-120 food and reach ~20% at 50-64 zombies; the best mix is 20 zombies / 120 food (12.5% caught, 48% starved, 39% survived). Starvation is still the most common outcome in every cell (48-100%), less dominant than at 45 degrees. **Adopted by the user (2026-11-24): 120-degree field of view, 20 zombies, 120 food as defaults (PRD updated).**
2. **Degenerate equilibrium: silent human vs wandering zombies.** If silence dominates, zombies converge to random search and the human to "stand still, pick up only when needed". Detection: noise events per minute -> 0 and zombie search dispersion flat. Mitigations: food respawn (forces movement), larger zombie counts, or a small probability that zombies hear walking up to 20 m.
3. **Non-stationarity and strategy cycling.** Addressed by the PFSP opponent pool and exploitability probes; still the main source of training instability.
4. **Long-horizon credit assignment.** Starvation consequences arrive ~180 decisions later. Mitigations: `gamma 0.995`, recurrent policies with 64-step BPTT, hunger timer in the observation. Fallback: macro-actions (e.g. "go to house k", "go to food j") if flat actions plateau.
5. **Zombie sparse reward.** Shaping only in S0-S1; if catch rate in S2 stays near zero, the balance parameters (risk 1) are the lever, not more shaping.
6. **Host GPU.** The pilot runs on macOS, where Docker cannot access the Apple GPU, so pilot training is CPU-only with a small `num_envs` (128-256) and is limited to curriculum stage S0/S1. Full training moves to a Linux server with an NVIDIA Tesla P100 and the NVIDIA Container Toolkit. The P100 constraints and server sizing (24 cores, 64 GB RAM) are described in section 6; CPU cores remain the main throughput factor.
7. **Determinism.** `f32` results are deterministic only for the same binary and CPU architecture; replays store the build hash. Parallelism is across envs only, never inside an env.
8. **Build complexity of PyO3 wheels in Docker.** Contained in a multi-stage build; validated in M0/M2.

**Open questions for the user**

Q1-Q6 were answered on 2026-11-24 (see the header), as was the server sizing (24 CPU cores, 64 GB RAM). Open:

- Q7 was answered: zombie speed was raised to 0.7 m/s (PRD changed) and, on 2026-12-01, to 0.8 m/s after `league-s0small-short8` (4.8.9). See risk 1 for the re-run sweep; see risk 1 for the re-run sweep. After the field-of-view experiments the user adopted a 120-degree human field of view with 20 zombies and 120 food as defaults (2026-11-24); catch rates are re-evaluated with learned zombies in M5.

---

## 9. Incremental implementation plan

Each milestone ends with something runnable through `docker compose` / `make` and covered by tests.

| Milestone | Deliverable | Runnable / testable result |
|---|---|---|
| **M0 Scaffold** | Repo layout, Cargo workspace, `pyproject.toml`, `dev` image, `Makefile`, `compose.yaml`, CI running `make test` | `make test` passes in a container on an empty skeleton. |
| **M1 Simulation core** | `zai-sim`: map generation, movement, collisions, doors, food, hunger, noise routing, LOS, obs/state encoding, rewards, termination | Unit tests per rule (door twin logic, speed formula, noise ranges, starvation, contact death); property tests (no entity inside walls); determinism test (same seed + actions -> same state hash); `criterion` benchmark reporting env steps/s. Headless CLI runs random agents. |
| **M2 Python env + scripted bots + balance sweep** | `zai-py` `VecEnv`/`Env`, `zai_env` PettingZoo/Gymnasium wrappers, scripted human/zombie bots, sweep script | PettingZoo `parallel_api_test` passes; Rust-vs-Python obs parity test; sweep report (catch rate and survival by zombie/food count) used to settle defaults (risk 1). |
| **M3 Server + top-down viewer** | `zai-server` match manager, viewer WebSocket, replay storage, metrics API; `web` top-down view | Scripted-bot match visible live in the browser at x1-x16; replay playback; metrics endpoint accepts and serves test data. |
| **M4 Human training** | `zai_rl` recurrent PPO for the human vs scripted zombies (S0), trainer image with GPU override, TensorBoard + metrics push | Human survival beats the scripted human baseline on S0; curves visible in the viewer. |
| **M5 Zombie training** | MAPPO with shared params and centralized critic vs scripted human (S0) | Zombie catch rate beats the scripted zombie baseline on S0. |
| **M6 Co-training + arena** (plan in section 4.8) | M6.0 throughput profiling; M6.1 observation layout v2 (constant normalization) with distilled starting checkpoints; M6.2 Rust episode tactic counters; M6.3 `MatchTrainingEnv` with env groups A/B/C in one league trainer, snapshot pool with PFSP and imbalance guard; M6.4 arena with cross-play Elo, anchors, exploitability probe and the viewer league panel; M6.5 curriculum gates `s0_small` -> S0 -> S1 | League passes the `s0_small` and S0 gates and advances automatically; on S1 both sides gain >= +100 Elo over their S1 starters against fixed anchors, without cycling (section 4.8.8); Elo, cross-play, gate and tactic metric panels in the viewer. |
| **M7 gRPC agents + 3D view** (plan in section 4.9, CPU-only, in parallel with M6) | M7.0 `agent.proto`, tonic listener on 50051, `GetInfo`, Python stubs; M7.1 remote sides in the match loop (lockstep), `CreateMatch` / `Play`; M7.2 `zai_agent` client, `make play`, obs parity test; M7.3 realtime mode, token/TLS exposure, CPU `arena` container and league showcase; M7.4 first-person mode of the 3D view with per-snapshot visibility; M7.5 acceptance | Arena drives a live server match with two checkpoints over gRPC; obs parity with training verified by a hash test; 3D view follows the human. Made concrete in section 4.9.8: per-tick obs/state hashes bit-equal to `zai_sim.Env` on the same seed and actions, version mismatches refused, lockstep and realtime modes, first-person view from the human's position and heading showing only what the human sees, live and in replays. |
| **M8 Full spec runs** | S2 training at PRD values, long runs, ablations (zombie communication, noise sigma, respawn) | Report on emergent tactics using section 4.5 metrics vs baselines. Optional since 2026-12-02: the definition of done (section 4.10) is measured on S1. |

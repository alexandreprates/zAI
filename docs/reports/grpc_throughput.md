# gRPC lockstep throughput (M7.2, 2026-11-28)

One live match, both sides remote and driven by one Python process (`zai_agent.Client`, two
`play` tasks under `asyncio.gather`), randomly initialized CPU PyTorch actors of the trained
sizes (human GRU 256, zombie GRU 128, `torch.set_num_threads(1)`), sampled actions, speed 0
(unthrottled lockstep). Server: the release `zai-server` image; client: the dev container, on
the same host, over the compose network. 5 episodes per case.

| Case | Decisions | Time | Decisions/s | ms per decision |
|---|---|---|---|---|
| `s0_small` (75 m, 3 zombies, 300 s cap) | 1440 | 7.2 s | 201 | 5.0 |
| PRD defaults (500 m, 20 zombies, 120 s cap) | 900 | 5.2 s | 174 | 5.7 |

Measured while the GPU server's CPU was busy with three zombie fine-tunes (diagnostic D3 of
`docs/ARCHITECTURE.md` 4.8.9, 10 simulation threads each), so these are lower bounds; the plan
estimated 500-1000 decisions/s on an idle CPU (4.9.4). Either way a 20 min S2 episode (2400
decisions) takes ~12-15 s, realtime play needs 2-32 decisions/s, and batched Elo cross-play
stays in-process (decision E11): in-process `VecEnv` evaluation runs ~10 k env steps/s.

## Idle-CPU re-measurement (M7.5, 2026-11-30)

GPU server right after a reboot (24 cores, load < 1, GPU idle). Trained checkpoints
(`league-s0small-short3` human and zombie `latest.pt`), both sides remote from one
`make play-gpu ... --speed 0 --episodes 5` process (cu126 trainer image, CPU-only), release
server container on the same host.

| Case | torch threads | Decisions per episode | s per episode | Decisions/s |
|---|---|---|---|---|
| `s0_small` | 24 (torch default) | 600 | 4.2 | ~143 |
| `s0_small` | 1 | 600 | 3.4 | ~176 |
| PRD defaults (20 zombies) | 1 | 180-720 (starved) | | ~155-165 |

Split, from `act()` timed in-process on the same checkpoints (batch 1): human 2.3 ms, zombie
team 2.3 ms with one thread (5.1 / 8.2 ms with 24), so ~4.5 of the ~5.7 ms per decision are
Python/PyTorch per-call overhead of the two client policies; server step plus the two gRPC
round trips take ~1.2 ms. An idle CPU therefore does not raise the M7.2 numbers: the 500-1000
decisions/s estimate of 4.9.4 assumed cheaper client inference. Not worth optimizing now
(realtime needs <= 32 decisions/s, cross-play stays in-process per E11); if it ever matters,
the levers are fewer per-call ops in `RecurrentHumanPolicy.act` / `RecurrentZombiePolicy.act`
(sampling without `Categorical`, `inference_mode`) or ONNX inference on the client. Since
oversubscription cost ~20%, `zai_agent.play` and `arena.showcase` now default to
`--threads 1`.

Reproduce: `make play-gpu ARGS="--human <ckpt> --zombies <ckpt> --config /app/configs/env/s0_small.yaml --speed 0 --episodes 5"`
and divide the decisions by the time between consecutive episode log lines.

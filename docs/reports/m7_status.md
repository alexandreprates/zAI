# M7 status (2026-11-28, branch `m7`)

Plan: `docs/ARCHITECTURE.md` 4.9 (decisions E1-E13 accepted, all option a).

Done and committed (all `make test` / `make lint` green, incl. vitest):
- M7.0 protocol and codegen (`proto/zai/v1/agent.proto`, `build.rs`, `GetInfo`, Python stubs
  with drift check, `make proto`).
- M7.1 remote sides in lockstep (`remote.rs`, two-phase match loop, `waiting` status, join /
  action timeouts, disconnect and invalid-action failures, remote match cap,
  `ReplayAgent::Remote`), `tests/grpc.rs` incl. byte-for-byte obs parity with a local `Env`.
- M7.2 `zai_agent` client, `make play`, parity test on `s0_small`, S0 and the defaults
  (`zai_agent.parity`, `test_grpc_parity.py`), throughput report `grpc_throughput.md`.
- M7.3 realtime mode, `ZAI_AGENT_TOKEN`, Caddy gRPC TLS site (port 50052), `arena` compose
  service, `arena.showcase`, `make showcase`, `make grpc-smoke`.
- M7.4 first-person view (`seen_zombies` / `seen_food` in snapshots, camera modes, radial fog,
  x-ray, HUD additions, seen outlines in 2D). Not done: front/back door labels inside a house.

Done in M7.5 (2026-11-30, GPU server, idle after a reboot):
- Criterion 2: `make play-gpu` with `league-s0small-short3` human and zombie checkpoints, both
  sides remote, on `s0_small` at x4 (300 s of game in 75.7 s) and realtime x16 (19.5 s, no
  timeout); replays `m1796036116-11-e0` / `m1796036202-12-e0` name both remote sides and
  their models and re-simulate in `zai_sim.Env` to the recorded `final_hash`.
- `make grpc-smoke` from the `arena` container against the server container: parity OK on
  `s0_small`, S0 and the defaults, sampled and deterministic.
- Criterion 4: the v1 checkpoint `human-s0-gpu1` played 3 S0 episodes over gRPC through the
  adapter against the scripted zombies (obs v2 server), surviving all three.
- Criterion 7: re-measured, ~176 decisions/s on `s0_small` and ~160/s on the defaults; the
  client's batch-1 inference is ~80% of the time, so an idle CPU does not change the picture
  (`grpc_throughput.md`). `zai_agent.play` / `arena.showcase` now default to one torch thread
  (+23%).
- Criterion 5: `make showcase` next to `league-s0small-short4` switched matches on every new
  snapshot (starter -> h0001/z0001 at 11:26, h0002/z0002 at 11:46, z0003 at 12:05, z0004 at
  12:21), stopping the old match through the HTTP API each time.

Still open for M7.5 (acceptance, 4.9.8):
- Criterion 6: browser check of first person (live, replay with seek, only `seen_*` with x-ray
  off, >= 50 fps at 1080p with `?fps=1`); needs a person at a browser.
- `CLAUDE.md` commands and the section 9 row; then merge `m6` / `m7` towards `main`.

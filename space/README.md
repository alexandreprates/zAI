---
title: zAI Replays
emoji: 🧟
colorFrom: green
colorTo: gray
sdk: docker
app_port: 8080
pinned: false
short_description: Replays of trained humans-vs-zombies agents, in 2D and 3D
---

# zAI replays

Replay viewer for [zAI](https://github.com/alexandreprates/zAI), a humans-vs-zombies survival
game used as a multi-agent reinforcement learning environment: one recurrent policy controls
the single human, another is shared by the zombies.

Pick an episode under **Replays**, or a run under **Training runs** to see its curves and the
episodes recorded during training. The toolbar switches between the top-down 2D view and the
3D view (follow, orbit or first-person camera), and the slider seeks inside the episode.

The Space runs the project's game server in read-only mode: it re-simulates the recorded
action logs for playback, and does not start new matches. Replays, ONNX models and training
metrics come from
[alexandreprates/zAI-checkpoints](https://huggingface.co/alexandreprates/zAI-checkpoints).

#!/usr/bin/env bash
# Door diagnostic of a league (python -m arena.door_probe, criterion H3) on the GPU, started
# once the experiment queue is empty and no trainer is running. The container is named
# `zai-train-doorprobe-ID`, so a queue started meanwhile waits for it. Run from the repository
# root, detached:
#
#   nohup setsid scripts/door_probe.sh ID [arena.door_probe arguments] \
#     >>logs/experiments/ID-doorprobe.log 2>&1 &
set -euo pipefail

run="${1:?usage: scripts/door_probe.sh RUN_ID [arena.door_probe arguments]}"
shift

compose() {
  if [[ "${ZAI_CPU:-0}" == 1 ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
    docker compose "$@"
  else
    docker compose -f compose.yaml -f compose.gpu.yaml "$@"
  fi
}

busy() {
  [[ -s logs/queue/pending.txt ]] || docker ps --format '{{.Names}}' | grep -q '^zai-train-'
}

echo "$(date '+%F %T') waiting for the queue and the GPU"
# The queue is between two experiments for a moment: require two quiet checks in a row.
quiet=0
while [[ "$quiet" -lt 2 ]]; do
  if busy; then quiet=0; else quiet=$((quiet + 1)); fi
  sleep 60
done
echo "$(date '+%F %T') door diagnostic of $run"
compose --profile train build trainer
compose --profile train run --rm -T --name "zai-train-doorprobe-$run" trainer \
  python -m arena.door_probe --run-id "$run" "$@"
echo "$(date '+%F %T') done: door diagnostic of $run"

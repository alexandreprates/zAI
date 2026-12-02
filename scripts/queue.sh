#!/usr/bin/env bash
# Experiment queue: runs `scripts/experiment.sh run` lines one after the other in a process
# detached from the terminal, so runs chain without anyone attached. Run from the repository
# root (`make queue-*`).
#
#   scripts/queue.sh add --run-id ID --config configs/train/<file>.yaml [...]   # as experiment.sh run
#   scripts/queue.sh start     # start the detached runner (no-op when it is running)
#   scripts/queue.sh status    # runner, pending and finished experiments
#   scripts/queue.sh stop      # save the running experiment's state and stop the runner
#
# State lives in logs/queue/: pending.txt (one experiment per line), done.txt, runner.log. An
# interrupted experiment stays first in pending.txt with --resume added, so `start` continues
# it; a failed one stays first as it is and the runner stops.
set -euo pipefail

DIR=logs/queue
PENDING="$DIR/pending.txt"
DONE="$DIR/done.txt"
PID="$DIR/runner.pid"
LOG="$DIR/runner.log"
INTERRUPTED=75
mkdir -p "$DIR"
touch "$PENDING" "$DONE"

running() {
  [[ -f "$PID" ]] && kill -0 "$(cat "$PID")" 2>/dev/null
}

trainer() {
  docker ps --format '{{.Names}}' | grep '^zai-train-' | head -n 1 || true
}

notify() {
  echo "$(date '+%F %T') $1"
  if command -v notify-send >/dev/null 2>&1; then
    notify-send "zAI" "$1" 2>/dev/null || true
  fi
}

run_id() {
  sed -n 's/.*--run-id \([^ ]*\).*/\1/p' <<<"$1"
}

loop() {
  while true; do
    line="$(head -n 1 "$PENDING")"
    if [[ -z "$line" ]]; then
      notify "queue empty, runner stops"
      break
    fi
    # One trainer at a time on the GPU, also one started outside the queue.
    while [[ -n "$(trainer)" ]]; do sleep 30; done
    id="$(run_id "$line")"
    notify "starting $id"
    read -r -a args <<<"$line"
    set +e
    scripts/experiment.sh run "${args[@]}"
    status=$?
    set -e
    if [[ "$status" == 0 ]]; then
      echo "$(date '+%F %T') $line" >>"$DONE"
      tail -n +2 "$PENDING" >"$PENDING.tmp"
      mv "$PENDING.tmp" "$PENDING"
      notify "finished $id"
      continue
    fi
    if [[ "$status" == "$INTERRUPTED" ]]; then
      if [[ "$line" != *"--resume"* ]]; then
        { echo "$line --resume"; tail -n +2 "$PENDING"; } >"$PENDING.tmp"
        mv "$PENDING.tmp" "$PENDING"
      fi
      notify "interrupted $id, state saved; 'start' continues it"
    else
      notify "FAILED $id with status $status (logs/experiments/$id.log); runner stops"
    fi
    break
  done
}

command="${1:-}"
shift || true
case "$command" in
  add)
    [[ $# -gt 0 ]] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
    [[ -n "$(run_id "$*")" ]] || { echo "missing --run-id" >&2; exit 2; }
    echo "$*" >>"$PENDING"
    echo "queued: $*"
    ;;
  start)
    if running; then
      echo "runner already running (pid $(cat "$PID"))"
    else
      nohup setsid "$0" _loop >>"$LOG" 2>&1 &
      echo $! >"$PID"
      echo "runner started (pid $!, log $LOG)"
    fi
    ;;
  _loop)
    loop
    ;;
  status)
    if running; then echo "runner: running (pid $(cat "$PID"))"; else echo "runner: stopped"; fi
    echo "trainer container: $(trainer)"
    echo "pending:"
    sed 's/^/  /' "$PENDING"
    echo "finished (last 5):"
    tail -n 5 "$DONE" | sed 's/^/  /'
    ;;
  stop)
    current="$(trainer)"
    if [[ -n "$current" ]]; then
      scripts/experiment.sh stop "${current#zai-train-}"
    fi
    if running; then
      # Without a trainer the runner is waiting or between steps: end it directly.
      [[ -n "$current" ]] || kill "$(cat "$PID")" 2>/dev/null || true
      echo "runner stopping"
    else
      echo "runner was not running"
    fi
    ;;
  *)
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac

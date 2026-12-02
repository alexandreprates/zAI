#!/usr/bin/env bash
# One league experiment, end to end: server, arena next to the trainer, final arena round, run
# report and the push to the Hugging Face Hub. Run from the repository root (`make experiment`).
#
#   scripts/experiment.sh run --run-id ID --config configs/train/<file>.yaml \
#       [--total-steps N] [--seed N] [--hold-stage] [--resume] [--no-push] [--train-only] [--cpu]
#   scripts/experiment.sh stop ID      # save the state and stop (resume later with --resume)
#   scripts/experiment.sh finish ID    # final arena round, report and push of a finished run
#
# The trainer saves its state and exits with status 75 on SIGTERM / SIGINT; `run` then stops the
# arena and skips the report and the push, since the run is not finished.
set -euo pipefail
unset DOCKER_DEFAULT_PLATFORM

INTERRUPTED=75
PROBES=76  # the trainer saved and exited because a gate needs the probes
STOP_GRACE_S=300

usage() {
  sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}

compose() {
  if [[ "${ZAI_CPU:-0}" == 1 ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
    docker compose "$@"
  else
    docker compose -f compose.yaml -f compose.gpu.yaml "$@"
  fi
}

stop_arena() {
  if docker ps --format '{{.Names}}' | grep -qx "zai-arena-$1"; then
    docker stop "zai-arena-$1" >/dev/null
  fi
}

finish() {
  local run="$1" push="$2" out="docs/reports/$1.md"
  echo "== $run: final arena round"
  compose --profile train run --rm -T trainer \
    python -m arena.league --run-id "$run" --device cpu --once
  echo "== $run: trajectory analysis"
  compose --profile train run --rm -T trainer \
    python -m arena.trajectory --run-id "$run" >/dev/null
  echo "== $run: ablations (door mask, mixed team)"
  compose --profile train run --rm -T trainer \
    python -m arena.ablations --run-id "$run" >/dev/null
  echo "== $run: run report"
  if [[ -e "$out" ]]; then
    out="docs/reports/$run.generated.md"
    echo "docs/reports/$run.md exists, writing $out"
  fi
  compose --profile train run --rm -T trainer python -m arena.report --run-id "$run" >"$out"
  echo "report: $out"
  if [[ "$push" == 1 ]]; then
    echo "== $run: push to the Hugging Face Hub"
    make hf-push ARGS="--run $run"
  fi
}

command="${1:-}"
shift || true
case "$command" in
  stop)
    [[ $# -eq 1 ]] || usage
    docker stop -t "$STOP_GRACE_S" "zai-train-$1"
    ;;
  finish)
    [[ $# -eq 1 ]] || usage
    finish "$1" 1
    ;;
  run)
    run="" config="" steps="" resume=0 push=1 train_only=0 extra=()
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --run-id) run="$2"; shift 2 ;;
        --config) config="$2"; shift 2 ;;
        --total-steps) steps="$2"; shift 2 ;;
        --seed) extra+=(--seed "$2"); shift 2 ;;
        --hold-stage) extra+=(--hold-stage); shift ;;
        --resume) resume=1; shift ;;
        --no-push) push=0; shift ;;
        --train-only) train_only=1; shift ;;  # no arena, report or push (measurements)
        --cpu) export ZAI_CPU=1; shift ;;
        *) usage ;;
      esac
    done
    [[ -n "$run" && -n "$config" ]] || usage
    [[ -f "$config" ]] || { echo "no such config: $config" >&2; exit 2; }

    args=(--config "/app/$config" --run-id "$run")
    [[ -n "$steps" ]] && args+=(--total-steps "$steps")
    [[ "$resume" == 1 ]] && args+=(--resume "/checkpoints/league/$run/league.pt")
    args+=(${extra[@]+"${extra[@]}"})

    mkdir -p logs/experiments
    log="logs/experiments/$run.log"
    echo "== $run: server and images"
    compose up -d --build server
    compose --profile train build trainer
    if [[ "$train_only" == 0 ]]; then
      echo "== $run: arena (container zai-arena-$run)"
      stop_arena "$run"
      compose --profile train run -d --rm --name "zai-arena-$run" trainer \
        python -m arena.league --run-id "$run" --device cpu >/dev/null
    fi
    echo "== $run: trainer (container zai-train-$run, log $log)"
    while true; do
      set +e
      compose --profile train run --rm -T --name "zai-train-$run" trainer \
        python -m zai_rl.train_league "${args[@]}" 2>&1 | tee -a "$log"
      status="${PIPESTATUS[0]}"
      set -e
      [[ "$status" == "$PROBES" ]] || break
      # A gate needs the exploitability probes: run them alone on the GPU, then resume.
      echo "== $run: exploitability probes"
      compose --profile train run --rm -T --name "zai-train-$run" trainer \
        python -m arena.probe --run-id "$run" --side both 2>&1 | tee -a "$log"
      [[ "$resume" == 1 ]] || args+=(--resume "/checkpoints/league/$run/league.pt")
      resume=1
    done
    stop_arena "$run"
    if [[ "$status" == "$INTERRUPTED" ]]; then
      echo "== $run: interrupted, state saved; continue with the same command plus --resume"
      exit "$INTERRUPTED"
    fi
    if [[ "$status" != 0 ]]; then
      echo "== $run: trainer failed with status $status (see $log)" >&2
      exit "$status"
    fi
    [[ "$train_only" == 1 ]] || finish "$run" "$push"
    echo "== $run: done"
    ;;
  *) usage ;;
esac

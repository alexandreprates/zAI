#!/usr/bin/env bash
# Publishes the replay viewer as a Hugging Face Docker Space: stages the Space Dockerfile and
# README with the server and viewer sources, then uploads the tree (needs `hf auth login`).
#
# Usage: space/publish.sh [space id]   (default: alexandreprates/zAI-replays)
set -euo pipefail

SPACE_ID="${1:-alexandreprates/zAI-replays}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp "$ROOT/space/Dockerfile" "$ROOT/space/README.md" "$STAGE/"
cp "$ROOT/Cargo.toml" "$ROOT/Cargo.lock" "$STAGE/"
tar -C "$ROOT" \
  --exclude="node_modules" \
  --exclude="dist" \
  --exclude="target" \
  --exclude="__pycache__" \
  -cf - crates proto web \
  | tar -C "$STAGE" -xf -

REVISION="$(git -C "$ROOT" rev-parse --short HEAD)"
hf repos create "spaces/$SPACE_ID" --space-sdk docker --public --exist-ok
hf upload "spaces/$SPACE_ID" "$STAGE" . \
  --delete "*" \
  --commit-message "Publish the viewer from zAI $REVISION"

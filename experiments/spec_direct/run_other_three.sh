#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
LIMIT="${LIMIT:-200}"
cd "$ROOT"

# Sequential by default to avoid multiplying API concurrency and rate-limit errors.
for dataset in musique_4hop hover proofwriter; do
  echo "Starting $dataset ($LIMIT instances)"
  "$PYTHON" -m experiments.spec_direct.batch --dataset "$dataset" --limit "$LIMIT"
done

#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
RUN_NAME="${RUN_NAME:-en200_weights}"
LOG_DIR="${LOG_DIR:-experiments/weight_sensitivity/background_logs}"
mkdir -p "$LOG_DIR"
ARGS=(--run-name "$RUN_NAME")
if [[ -n "${LIMIT:-}" ]]; then
  ARGS+=(--limit "$LIMIT")
fi
nohup "$PYTHON_BIN" -u -m experiments.weight_sensitivity.run "${ARGS[@]}" "$@" \
  > "$LOG_DIR/$RUN_NAME.console.log" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$LOG_DIR/$RUN_NAME.pid"
printf 'Started offline analysis pid=%s\nLog: %s/%s.console.log\n' "$PID" "$LOG_DIR" "$RUN_NAME"

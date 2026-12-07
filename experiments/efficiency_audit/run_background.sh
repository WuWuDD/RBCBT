#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON_BIN="${PYTHON_BIN:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
LIMIT="${LIMIT:-20}"
RUN_NAME="${RUN_NAME:-entailmentbank_efficiency_${LIMIT}}"
CONFIG="${CONFIG:-experiments/efficiency_audit/config.yaml}"
LOG_DIR="${LOG_DIR:-background_logs/efficiency_audit}"
mkdir -p "$LOG_DIR"
if [[ -s "$LOG_DIR/$RUN_NAME.pid" ]]; then
  pid="$(<"$LOG_DIR/$RUN_NAME.pid")"
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    printf 'PID %s is still active; inspect it before starting this run again.\n' "$pid"
    exit 1
  fi
fi
nohup "$PYTHON_BIN" -u -m experiments.efficiency_audit.run \
  --config "$CONFIG" --stage all --limit "$LIMIT" --run-name "$RUN_NAME" \
  >> "$LOG_DIR/$RUN_NAME.console.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$LOG_DIR/$RUN_NAME.pid"
printf 'Started pid=%s; log=%s\n' "$!" "$LOG_DIR/$RUN_NAME.console.log"

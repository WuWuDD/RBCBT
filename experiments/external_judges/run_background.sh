#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON_BIN="${PYTHON_BIN:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
LIMIT="${LIMIT:-200}"
RUN_NAME="${RUN_NAME:-entailmentbank_external_${LIMIT}}"
CONFIG="${CONFIG:-experiments/external_judges/config.yaml}"
LOG_DIR="${LOG_DIR:-background_logs/external_judges}"
mkdir -p "$LOG_DIR"
if [[ -s "$LOG_DIR/$RUN_NAME.pid" ]]; then
  pid="$(<"$LOG_DIR/$RUN_NAME.pid")"
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    printf 'PID %s is still active; inspect it before starting this run again.\n' "$pid"
    exit 1
  fi
fi
args=(--config "$CONFIG" --stage all --limit "$LIMIT" --run-name "$RUN_NAME")
if [[ -n "${JUDGES:-}" ]]; then args+=(--judges "$JUDGES"); fi
nohup "$PYTHON_BIN" -u -m experiments.external_judges.run "${args[@]}" \
  >> "$LOG_DIR/$RUN_NAME.console.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$LOG_DIR/$RUN_NAME.pid"
printf 'Started pid=%s; log=%s\n' "$!" "$LOG_DIR/$RUN_NAME.console.log"

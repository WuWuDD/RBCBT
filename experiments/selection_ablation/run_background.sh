#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
CONFIG="${CONFIG:-experiments/selection_ablation/config.yaml}"
RUN_NAME="${RUN_NAME:-en200_selection}"
LIMIT="${LIMIT:-200}"
STAGE="${STAGE:-all}"
LOG_DIR="${LOG_DIR:-experiments/selection_ablation/background_logs}"

if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
  printf 'RUN_NAME must contain only letters, numbers, dot, underscore or hyphen.\n' >&2
  exit 1
fi
mkdir -p "$LOG_DIR"
PID_FILE="$LOG_DIR/$RUN_NAME.pid"
LOG_FILE="$LOG_DIR/$RUN_NAME.log"
# Serialize launches; the Python runner also locks the actual output directory.
exec 9>"$LOG_DIR/$RUN_NAME.launch.lock"
flock -n 9 || { printf 'A launch is already in progress.\n' >&2; exit 1; }
if [[ -f "$PID_FILE" ]]; then
  previous="$(<"$PID_FILE")"
  if [[ "$previous" =~ ^[0-9]+$ ]] && kill -0 "$previous" 2>/dev/null; then
    printf 'PID %s is still alive. Inspect it before starting another job.\n' "$previous"
    exit 1
  fi
fi
nohup "$PYTHON" -u -m experiments.selection_ablation.run \
  --config "$CONFIG" --run-name "$RUN_NAME" --limit "$LIMIT" --stage "$STAGE" \
  >> "$LOG_FILE" 2>&1 < /dev/null 9>&- &
pid=$!
printf '%s\n' "$pid" > "$PID_FILE"
printf 'Started pid=%s run=%s limit=%s stage=%s\n' "$pid" "$RUN_NAME" "$LIMIT" "$STAGE"
printf 'Monitor: tail -F "%s"\n' "$LOG_FILE"
printf 'The log is appended on restart; matching completed stages are retained.\n'

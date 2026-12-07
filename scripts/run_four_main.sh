#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
CONFIG="${CONFIG:-configs/5.6luna_juai.yaml}"
LIMIT="${LIMIT:-500}"
OUTPUT_BASE="${OUTPUT_BASE:-outputs/runsF/5.6luna}"
LOG_DIR="${LOG_DIR:-background_logs/four_main_500}"
START_DELAY_SECONDS="${START_DELAY_SECONDS:-5}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf 'Python interpreter is not executable: %s\n' "$PYTHON_BIN" >&2
  exit 1
fi

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  printf 'OPENAI_API_KEY is not set in this shell.\n' >&2
  exit 1
fi

cd "$PROJECT_ROOT"

if [[ ! -f "$CONFIG" ]]; then
  printf 'Config file does not exist: %s\n' "$CONFIG" >&2
  exit 1
fi

mkdir -p "$LOG_DIR" "$OUTPUT_BASE"

datasets=(
  "entailmentbank_hard"
  "musique_4hop"
  "finqa_hard"
  "proofwriter_hard"
)

declare -A target_runs=(
  [entailmentbank_hard]="Final_entail_hard_500_5.6luna"
  [musique_4hop]="Final_musique_4hop_500_5.6luna"
  [finqa_hard]="Final_finqa_hard_500_5.6luna"
  [proofwriter_hard]="Final_proofwriter_hard_500_5.6luna"
)

launch_dataset() {
  local dataset="$1"
  local run_name="${target_runs[$dataset]}"
  local console_log="$LOG_DIR/${dataset}.console.log"
  local pid_file="$LOG_DIR/${dataset}.pid"
  local run_name_file="$LOG_DIR/${dataset}.run_name"

  if [[ -f "$pid_file" ]]; then
    local existing_pid
    existing_pid="$(<"$pid_file")"
    if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
      printf 'Already running %-14s pid=%s\n' "$dataset" "$existing_pid"
      return
    fi
  fi

  nohup "$PYTHON_BIN" -m src.main \
    --config "$CONFIG" \
    --dataset "$dataset" \
    --limit "$LIMIT" \
    --experiment main \
    --run-name "$run_name" \
    >"$console_log" 2>&1 &

  local pid=$!
  printf '%s\n' "$pid" >"$pid_file"
  printf '%s\n' "$run_name" >"$run_name_file"
  printf 'Started %-22s pid=%-8s run=%s\n' "$dataset" "$pid" "$run_name"
}

for index in "${!datasets[@]}"; do
  launch_dataset "${datasets[$index]}"
  if (( index + 1 < ${#datasets[@]} )); then
    sleep "$START_DELAY_SECONDS"
  fi
done

cat <<EOF_STATUS

All four 400-instance jobs were launched without --resume.
Outputs: $PROJECT_ROOT/$OUTPUT_BASE
Logs:   $PROJECT_ROOT/$LOG_DIR

Monitor logs:
  tail -F "$LOG_DIR"/*.console.log

Check processes:
  ps -fp \$(paste -sd, "$LOG_DIR"/*.pid)

Rerunning the script rebuilds the same targets and reuses matching LLM cache entries.
EOF_STATUS

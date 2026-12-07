#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
CONFIG="${CONFIG:-configs/5.6luna_set_level_pess_juai.yaml}"
LIMIT="${LIMIT:-20}"
OUTPUT_BASE="${OUTPUT_BASE:-outputs/runsF/5.6luna_juai_setpess}"
LOG_DIR="${LOG_DIR:-background_logs/set_level_main_${LIMIT}}"
START_DELAY_SECONDS="${START_DELAY_SECONDS:-5}"
RUN_PREFIX="${RUN_PREFIX:-SetLevel}"
MODEL_TAG="${MODEL_TAG:-5.6luna}"
RESUME="${RESUME:-0}"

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

if [[ ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  printf 'LIMIT must be a positive integer: %s\n' "$LIMIT" >&2
  exit 1
fi

mkdir -p "$LOG_DIR" "$OUTPUT_BASE"

datasets=(
  "entailmentbank_hard"
  "musique_4hop"
  "finqa_hard"
  "proofwriter_hard"
)

run_name_for() {
  local dataset="$1"
  case "$dataset" in
    entailmentbank_hard)
      printf '%s\n' "${ENTAILMENTBANK_RUN_NAME:-${RUN_PREFIX}_entailmentbank_hard_${LIMIT}_${MODEL_TAG}}"
      ;;
    musique_4hop)
      printf '%s\n' "${MUSIQUE_RUN_NAME:-${RUN_PREFIX}_musique_4hop_${LIMIT}_${MODEL_TAG}}"
      ;;
    finqa_hard)
      printf '%s\n' "${FINQA_RUN_NAME:-${RUN_PREFIX}_finqa_hard_${LIMIT}_${MODEL_TAG}}"
      ;;
    proofwriter_hard)
      printf '%s\n' "${PROOFWRITER_RUN_NAME:-${RUN_PREFIX}_proofwriter_hard_${LIMIT}_${MODEL_TAG}}"
      ;;
    *)
      printf 'Unknown dataset: %s\n' "$dataset" >&2
      return 1
      ;;
  esac
}

launch_dataset() {
  local dataset="$1"
  local run_name
  run_name="$(run_name_for "$dataset")"
  local console_log="$LOG_DIR/${dataset}.console.log"
  local pid_file="$LOG_DIR/${dataset}.pid"
  local run_name_file="$LOG_DIR/${dataset}.run_name"
  local resume_args=()

  if [[ -f "$pid_file" ]]; then
    local existing_pid
    existing_pid="$(<"$pid_file")"
    if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
      printf 'Already running %-22s pid=%s run=%s\n' "$dataset" "$existing_pid" "$run_name"
      return
    fi
  fi

  if [[ "$RESUME" == "1" || "$RESUME" == "true" ]]; then
    resume_args=(--resume)
  fi

  nohup "$PYTHON_BIN" -m src.main \
    --config "$CONFIG" \
    --dataset "$dataset" \
    --limit "$LIMIT" \
    --output-dir "$OUTPUT_BASE" \
    --experiment main \
    --run-name "$run_name" \
    "${resume_args[@]}" \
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

Set-level main jobs launched.
Config:  $CONFIG
Limit:   $LIMIT per dataset
Outputs: $PROJECT_ROOT/$OUTPUT_BASE
Logs:    $PROJECT_ROOT/$LOG_DIR
Resume:  $RESUME

Monitor logs:
  tail -F "$LOG_DIR"/*.console.log

Check processes:
  ps -fp \$(paste -sd, "$LOG_DIR"/*.pid)

Run names:
EOF_STATUS
for dataset in "${datasets[@]}"; do
  printf '  %-22s %s\n' "$dataset" "$(run_name_for "$dataset")"
done

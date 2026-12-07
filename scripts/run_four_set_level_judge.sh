#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
CONFIG="${CONFIG:-configs/5.6luna_set_level_pess_juai.yaml}"
LIMIT="${LIMIT:-20}"
OUTPUT_BASE="${OUTPUT_BASE:-outputs/runsF/5.6luna_juai_setpess}"
STAGE="${STAGE:-judge_all}"
LOG_DIR="${LOG_DIR:-background_logs/set_level_${STAGE}_${LIMIT}}"
MAIN_LOG_DIR="${MAIN_LOG_DIR:-background_logs/set_level_main_${LIMIT}}"
START_DELAY_SECONDS="${START_DELAY_SECONDS:-2}"
RUN_PREFIX="${RUN_PREFIX:-SetLevel}"
MODEL_TAG="${MODEL_TAG:-5.6luna}"
ALLOW_PARTIAL="${ALLOW_PARTIAL:-0}"

case "$STAGE" in
  judge_all|judge_rstar|judge_ablation|judge_unified) ;;
  *)
    printf 'Unsupported STAGE: %s\n' "$STAGE" >&2
    printf 'Use judge_all, judge_rstar, judge_ablation, or judge_unified.\n' >&2
    exit 1
    ;;
esac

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

mkdir -p "$LOG_DIR"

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

run_is_ready() {
  local dataset="$1"
  local run_name="$2"
  local results_path="$OUTPUT_BASE/$run_name/results.jsonl"
  local main_pid_file="$MAIN_LOG_DIR/${dataset}.pid"

  if [[ -f "$main_pid_file" ]]; then
    local main_pid
    main_pid="$(<"$main_pid_file")"
    if [[ -n "$main_pid" ]] && kill -0 "$main_pid" 2>/dev/null; then
      printf 'Main run is still active for %s: pid=%s\n' "$dataset" "$main_pid" >&2
      return 1
    fi
  fi

  if [[ ! -s "$results_path" ]]; then
    printf 'Missing existing results: %s\n' "$results_path" >&2
    return 1
  fi

  local row_count
  row_count="$(awk 'NF {count += 1} END {print count + 0}' "$results_path")"
  if (( row_count < LIMIT )) && [[ "$ALLOW_PARTIAL" != "1" && "$ALLOW_PARTIAL" != "true" ]]; then
    printf 'Run has only %s/%s rows for %s. Set ALLOW_PARTIAL=1 to judge it anyway.\n' \
      "$row_count" "$LIMIT" "$dataset" >&2
    return 1
  fi
  return 0
}

launch_judge() {
  local dataset="$1"
  local run_name
  run_name="$(run_name_for "$dataset")"
  local console_log="$LOG_DIR/${dataset}.console.log"
  local pid_file="$LOG_DIR/${dataset}.pid"
  local run_name_file="$LOG_DIR/${dataset}.run_name"

  if [[ -f "$pid_file" ]]; then
    local existing_pid
    existing_pid="$(<"$pid_file")"
    if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
      printf 'Already judging %-21s pid=%s run=%s stage=%s\n' \
        "$dataset" "$existing_pid" "$run_name" "$STAGE"
      return
    fi
  fi

  if ! run_is_ready "$dataset" "$run_name"; then
    printf 'Skipped %-22s run=%s\n' "$dataset" "$run_name"
    return
  fi

  nohup "$PYTHON_BIN" -m src.main \
    --config "$CONFIG" \
    --dataset "$dataset" \
    --output-dir "$OUTPUT_BASE" \
    --run-name "$run_name" \
    --stage "$STAGE" \
    >"$console_log" 2>&1 &

  local pid=$!
  printf '%s\n' "$pid" >"$pid_file"
  printf '%s\n' "$run_name" >"$run_name_file"
  printf 'Started %-22s pid=%-8s run=%s stage=%s\n' "$dataset" "$pid" "$run_name" "$STAGE"
}

for index in "${!datasets[@]}"; do
  launch_judge "${datasets[$index]}"
  if (( index + 1 < ${#datasets[@]} )); then
    sleep "$START_DELAY_SECONDS"
  fi
done

cat <<EOF_STATUS

Four-dataset judge launch pass completed.
Stage:   $STAGE
Config:  $CONFIG
Outputs: $PROJECT_ROOT/$OUTPUT_BASE
Logs:    $PROJECT_ROOT/$LOG_DIR

Monitor logs:
  tail -F "$LOG_DIR"/*.console.log

Check processes:
  ps -fp \$(paste -sd, "$LOG_DIR"/*.pid)

Run names:
EOF_STATUS
for dataset in "${datasets[@]}"; do
  printf '  %-22s %s\n' "$dataset" "$(run_name_for "$dataset")"
done

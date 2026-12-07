#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
CONFIG="${CONFIG:-configs/gpt-5.6-terra_set_level_pess_juai.yaml}"
MODEL="${MODEL:-gpt-5.6-terra}"
BASE_URL="${BASE_URL:-https://cdn.juaiapi.com/v1}"
TARGET_VALID="${TARGET_VALID:-50}"
CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-300}"
OUTPUT_BASE="${OUTPUT_BASE:-outputs/runsF/gpt-5.6-terra_50_valid_juai}"
LOG_DIR="${LOG_DIR:-background_logs/gpt-5.6-terra_50_valid_juai}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
RUN_MAIN="${RUN_MAIN:-1}"
RUN_ABLATION="${RUN_ABLATION:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"

datasets=(
  "entailmentbank_hard"
  "musique_4hop"
  "hover_4hop_hard"
  "proofwriter_hard"
)

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf 'Python interpreter is not executable: %s\n' "$PYTHON_BIN" >&2
  exit 1
fi

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  printf 'OPENAI_API_KEY is not set in this shell.\n' >&2
  exit 1
fi

if [[ ! -f "$PROJECT_ROOT/$CONFIG" ]]; then
  printf 'Config file does not exist: %s\n' "$CONFIG" >&2
  exit 1
fi

if [[ ! "$TARGET_VALID" =~ ^[1-9][0-9]*$ ]]; then
  printf 'TARGET_VALID must be a positive integer: %s\n' "$TARGET_VALID" >&2
  exit 1
fi

if [[ ! "$CANDIDATE_LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  printf 'CANDIDATE_LIMIT must be a positive integer: %s\n' "$CANDIDATE_LIMIT" >&2
  exit 1
fi

if (( CANDIDATE_LIMIT < TARGET_VALID )); then
  printf 'CANDIDATE_LIMIT (%s) must be at least TARGET_VALID (%s).\n' "$CANDIDATE_LIMIT" "$TARGET_VALID" >&2
  exit 1
fi

if [[ ! "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]]; then
  printf 'MAX_PARALLEL must be a positive integer: %s\n' "$MAX_PARALLEL" >&2
  exit 1
fi

for flag_name in RUN_MAIN RUN_ABLATION SKIP_PREFLIGHT; do
  flag_value="${!flag_name}"
  if [[ "$flag_value" != "0" && "$flag_value" != "1" ]]; then
    printf '%s must be 0 or 1, got: %s\n' "$flag_name" "$flag_value" >&2
    exit 1
  fi
done

if [[ "$RUN_MAIN" == "0" && "$RUN_ABLATION" == "0" ]]; then
  printf 'Nothing to run: RUN_MAIN and RUN_ABLATION are both 0.\n' >&2
  exit 1
fi

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_BASE" "$LOG_DIR"

if [[ "$SKIP_PREFLIGHT" == "0" ]]; then
  printf 'Checking JUAI availability for %s...\n' "$MODEL"
  preflight_payload="$(
    printf '{"model":"%s","messages":[{"role":"user","content":"Reply with OK."}],"max_completion_tokens":32}' \
      "$MODEL"
  )"
  if ! curl -fsS \
    --connect-timeout 10 \
    --max-time 90 \
    -o /dev/null \
    -H "Authorization: Bearer $OPENAI_API_KEY" \
    -H "Content-Type: application/json" \
    -d "$preflight_payload" \
    "$BASE_URL/chat/completions"; then
    printf '\nTerra preflight failed; no dataset jobs were started.\n' >&2
    exit 1
  fi
  printf 'Terra preflight succeeded.\n'
fi

run_one() {
  local dataset="$1"
  local run_name="${MODEL}_${dataset}_${TARGET_VALID}_valid"

  printf '\n[%s] dataset=%s run=%s\n' \
    "$(date '+%F %T')" "$dataset" "$run_name"

  if [[ "$RUN_MAIN" == "1" ]]; then
    "$PYTHON_BIN" -m src.main \
      --config "$CONFIG" \
      --dataset "$dataset" \
      --limit "$CANDIDATE_LIMIT" \
      --target-valid "$TARGET_VALID" \
      --output-dir "$OUTPUT_BASE" \
      --experiment main \
      --run-name "$run_name"
  fi

  if [[ "$RUN_ABLATION" == "1" ]]; then
    "$PYTHON_BIN" -m src.main \
      --config "$CONFIG" \
      --dataset "$dataset" \
      --output-dir "$OUTPUT_BASE" \
      --run-name "$run_name" \
      --stage ablation
  fi
}

active_pids=()
active_labels=()

wait_for_active_batch() {
  local failed=0
  local index

  for index in "${!active_pids[@]}"; do
    if wait "${active_pids[$index]}"; then
      printf '[completed] %s\n' "${active_labels[$index]}"
    else
      printf '[failed] %s\n' "${active_labels[$index]}" >&2
      failed=1
    fi
  done

  active_pids=()
  active_labels=()
  return "$failed"
}

launch_one() {
  local dataset="$1"
  local label="${MODEL}_${dataset}_${TARGET_VALID}_valid"
  local console_log="$LOG_DIR/${label}.console.log"

  run_one "$dataset" 2>&1 \
    | sed -u "s/^/[$label] /" \
    | tee "$console_log" &
  active_pids+=("$!")
  active_labels+=("$label")
  printf '[started]   %-42s pid=%-8s log=%s\n' "$label" "$!" "$console_log"
}

for dataset in "${datasets[@]}"; do
  launch_one "$dataset"
  if (( ${#active_pids[@]} >= MAX_PARALLEL )); then
    wait_for_active_batch
  fi
done

if (( ${#active_pids[@]} > 0 )); then
  wait_for_active_batch
fi

printf '\nAll Terra runs completed.\n'
printf 'Outputs: %s/%s\n' "$PROJECT_ROOT" "$OUTPUT_BASE"
printf 'Logs:    %s/%s\n' "$PROJECT_ROOT" "$LOG_DIR"

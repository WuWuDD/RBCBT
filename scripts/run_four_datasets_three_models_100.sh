#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
TARGET_VALID="${TARGET_VALID:-50}"
CANDIDATE_LIMIT="${CANDIDATE_LIMIT:-300}"
OUTPUT_BASE="${OUTPUT_BASE:-outputs/runsF/cross_models_50_valid_juai}"
LOG_DIR="${LOG_DIR:-background_logs/cross_models_50_valid_juai}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
RUN_MAIN="${RUN_MAIN:-1}"
RUN_ABLATION="${RUN_ABLATION:-1}"

configs=(
  "configs/cross_model_1_juai.yaml"
  "configs/cross_model_2_juai.yaml"
  "configs/cross_model_3_juai.yaml"
)

model_slots=(
  "deepseek-v4-flash"
  "claude-sonnet-5"
  "gemini-3-flash"
)

datasets=(
  "entailmentbank_hard"
)

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf 'Python interpreter is not executable: %s\n' "$PYTHON_BIN" >&2
  exit 1
fi

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  printf 'OPENAI_API_KEY is not set in this shell.\n' >&2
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

for flag_name in RUN_MAIN RUN_ABLATION; do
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

for config in "${configs[@]}"; do
  if [[ ! -f "$config" ]]; then
    printf 'Config file does not exist: %s\n' "$config" >&2
    exit 1
  fi

  if grep -Eq 'REPLACE_WITH_MODEL_[123]' "$config"; then
    printf 'Model placeholder has not been filled in: %s\n' "$config" >&2
    exit 1
  fi
done

run_one() {
  local config="$1"
  local model_slot="$2"
  local dataset="$3"
  local run_name="${model_slot}_${dataset}_${TARGET_VALID}_valid"

  printf '\n[%s] config=%s dataset=%s run=%s\n' \
    "$(date '+%F %T')" "$config" "$dataset" "$run_name"

  if [[ "$RUN_MAIN" == "1" ]]; then
    "$PYTHON_BIN" -m src.main \
      --config "$config" \
      --dataset "$dataset" \
      --limit "$CANDIDATE_LIMIT" \
      --target-valid "$TARGET_VALID" \
      --output-dir "$OUTPUT_BASE" \
      --experiment main \
      --run-name "$run_name"
  fi

  if [[ "$RUN_ABLATION" == "1" ]]; then
    "$PYTHON_BIN" -m src.main \
      --config "$config" \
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
  local config="$1"
  local model_slot="$2"
  local dataset="$3"
  local label="${model_slot}_${dataset}_${TARGET_VALID}_valid"
  local console_log="$LOG_DIR/${label}.console.log"

  run_one "$config" "$model_slot" "$dataset" >"$console_log" 2>&1 &
  active_pids+=("$!")
  active_labels+=("$label")
  printf '[started]   %-42s pid=%-8s log=%s\n' "$label" "$!" "$console_log"
}

# All configured models run only the first dataset. With three models and
# MAX_PARALLEL >= 3, the three model jobs start concurrently.
for model_index in "${!configs[@]}"; do
  for dataset in "${datasets[@]}"; do
    launch_one \
      "${configs[$model_index]}" \
      "${model_slots[$model_index]}" \
      "$dataset"

    if (( ${#active_pids[@]} >= MAX_PARALLEL )); then
      wait_for_active_batch
    fi
  done
done

if (( ${#active_pids[@]} > 0 )); then
  wait_for_active_batch
fi

printf '\nAll requested runs completed.\n'
printf 'Outputs: %s/%s\n' "$PROJECT_ROOT" "$OUTPUT_BASE"
printf 'Logs:    %s/%s\n' "$PROJECT_ROOT" "$LOG_DIR"

#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="$PROJECT_ROOT/scripts/run_set_level_predicate_match.sh"
PYTHON_BIN="${PYTHON_BIN:-/home/huadong/ICRAG-EXP/.conda/bin/python}"
CONFIG="${CONFIG:-configs/5.6luna_set_level_pess_juai.yaml}"
OUTPUT_BASE="${OUTPUT_BASE:-outputs/runsF/5.6luna_juai_setpess}"
LIMIT="${LIMIT:-300}"
RUN_PREFIX="${RUN_PREFIX:-SetLevelJV2}"
MODEL_TAG="${MODEL_TAG:-5.6luna}"
LOG_DIR="${LOG_DIR:-background_logs/predicate_match_${RUN_PREFIX}_${LIMIT}}"
COOLDOWN_SECONDS="${COOLDOWN_SECONDS:-60}"
DATASETS="${DATASETS:-musique_4hop finqa_hard proofwriter_hard}"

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
      printf 'Unsupported dataset: %s\n' "$dataset" >&2
      return 1
      ;;
  esac
}

validate_common() {
  if [[ ! -x "$PYTHON_BIN" ]]; then
    printf 'Python interpreter is not executable: %s\n' "$PYTHON_BIN" >&2
    exit 1
  fi
  if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    printf 'OPENAI_API_KEY is not set in this shell.\n' >&2
    exit 1
  fi
  if [[ ! -f "$PROJECT_ROOT/$CONFIG" ]]; then
    printf 'Config file does not exist: %s\n' "$PROJECT_ROOT/$CONFIG" >&2
    exit 1
  fi
  if [[ ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
    printf 'LIMIT must be a positive integer: %s\n' "$LIMIT" >&2
    exit 1
  fi
  if [[ ! "$COOLDOWN_SECONDS" =~ ^[0-9]+$ ]]; then
    printf 'COOLDOWN_SECONDS must be a nonnegative integer: %s\n' "$COOLDOWN_SECONDS" >&2
    exit 1
  fi
}

run_worker() {
  cd "$PROJECT_ROOT"
  read -r -a datasets <<< "$DATASETS"
  if (( ${#datasets[@]} == 0 )); then
    printf 'DATASETS is empty.\n' >&2
    exit 1
  fi

  local failures=0
  local index
  for index in "${!datasets[@]}"; do
    local dataset="${datasets[$index]}"
    local run_name
    run_name="$(run_name_for "$dataset")"
    local results_path="$OUTPUT_BASE/$run_name/results.jsonl"

    if [[ ! -s "$results_path" ]]; then
      printf '[%s] Missing existing results; skipped dataset=%s path=%s\n' \
        "$(date '+%F %T')" "$dataset" "$results_path"
      failures=$((failures + 1))
      continue
    fi

    printf '[%s] Started dataset=%s run=%s stage=predicate_match\n' \
      "$(date '+%F %T')" "$dataset" "$run_name"

    if "$PYTHON_BIN" -m src.main \
      --config "$CONFIG" \
      --dataset "$dataset" \
      --output-dir "$OUTPUT_BASE" \
      --run-name "$run_name" \
      --stage predicate_match; then
      printf '[%s] Finished dataset=%s run=%s\n' \
        "$(date '+%F %T')" "$dataset" "$run_name"
    else
      status=$?
      printf '[%s] Failed dataset=%s run=%s status=%s\n' \
        "$(date '+%F %T')" "$dataset" "$run_name" "$status"
      failures=$((failures + 1))
    fi

    if (( index + 1 < ${#datasets[@]} && COOLDOWN_SECONDS > 0 )); then
      printf '[%s] Cooling down for %ss before the next dataset.\n' \
        "$(date '+%F %T')" "$COOLDOWN_SECONDS"
      sleep "$COOLDOWN_SECONDS"
    fi
  done

  printf '[%s] Predicate-match worker completed; failures=%s.\n' \
    "$(date '+%F %T')" "$failures"
  return "$failures"
}

validate_common
mkdir -p "$PROJECT_ROOT/$LOG_DIR"

if [[ "${1:-}" == "--worker" ]]; then
  run_worker
  exit $?
fi

PID_FILE="$PROJECT_ROOT/$LOG_DIR/predicate_match.pid"
CONSOLE_LOG="$PROJECT_ROOT/$LOG_DIR/predicate_match.console.log"

if [[ -f "$PID_FILE" ]]; then
  existing_pid="$(<"$PID_FILE")"
  if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
    printf 'Predicate-match worker is already running: pid=%s\n' "$existing_pid"
    printf 'Log: %s\n' "$CONSOLE_LOG"
    exit 0
  fi
fi

nohup "$SCRIPT_PATH" --worker >"$CONSOLE_LOG" 2>&1 &
pid=$!
printf '%s\n' "$pid" >"$PID_FILE"

cat <<EOF
Started predicate-match worker: pid=$pid
Datasets: $DATASETS
Config:   $CONFIG
Outputs:  $PROJECT_ROOT/$OUTPUT_BASE
Log:      $CONSOLE_LOG

Monitor:
  tail -F "$CONSOLE_LOG"

Check:
  ps -fp "$pid"
EOF

#!/usr/bin/env bash

set -euo pipefail

PYTHON_BIN="/home/huadong/ICRAG-EXP/.conda/bin/python"
CONFIG="configs/5.6luna_set_level_pess_openai.yaml"
OUTPUT_DIR="outputs/runsF/5.6luna_juai_setpess"
RUN_NAME="Amusique_copy"
DATASET="musique_4hop"

run_stage() {
  local stage="$1"

  echo
  echo "========================================"
  echo "Running stage: $stage"
  echo "========================================"

  "$PYTHON_BIN" -m src.main \
    --config "$CONFIG" \
    --dataset "$DATASET" \
    --output-dir "$OUTPUT_DIR" \
    --run-name "$RUN_NAME" \
    --stage "$stage"
}

run_stage pess
run_stage rstar
run_stage predicate_match
run_stage judge_all
run_stage gold_coverage

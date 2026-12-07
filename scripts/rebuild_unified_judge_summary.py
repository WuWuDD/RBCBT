#!/usr/bin/env python3

"""Rebuild unified-judge summary artifacts without making any LLM calls."""

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.paper_metrics import summarize_unified_judge_rows, write_unified_judge_tables
from src.utils.io import read_jsonl, read_yaml, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild paper_summary_unified_judge.json and paper_tables_unified_judge.md."
    )
    parser.add_argument("--run-dir", required=True, help="Run directory containing unified_judge.jsonl.")
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=None,
        help="Paired bootstrap samples (default: judge.bootstrap_samples or 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Bootstrap seed (default: judge.random_order_seed or 2026).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    input_path = run_dir / "unified_judge.jsonl"
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing unified judge rows: {input_path}")

    rows = read_jsonl(input_path)
    if not rows:
        raise ValueError(f"No rows found in {input_path}")

    stored_config = read_yaml(run_dir / "config.yaml") if (run_dir / "config.yaml").is_file() else {}
    judge_config = dict(stored_config.get("judge") or {})
    if args.bootstrap_samples is not None:
        if args.bootstrap_samples < 100:
            raise ValueError("--bootstrap-samples must be at least 100")
        judge_config["bootstrap_samples"] = args.bootstrap_samples
    if args.seed is not None:
        judge_config["random_order_seed"] = args.seed

    summary = summarize_unified_judge_rows(rows, judge_config)
    summary_path = run_dir / "paper_summary_unified_judge.json"
    table_path = run_dir / "paper_tables_unified_judge.md"
    write_json(summary_path, summary)
    write_unified_judge_tables(table_path, summary)

    print(f"rows={summary['num_instances']}")
    print(f"summary={summary_path}")
    print(f"table={table_path}")


if __name__ == "__main__":
    main()

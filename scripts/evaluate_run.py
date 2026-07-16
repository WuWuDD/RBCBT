import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.evaluation.paper_metrics import summarize_paper_run, write_paper_tables
from src.utils.io import read_jsonl, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Path to a run directory or results.jsonl")
    args = parser.parse_args()
    run_path = Path(args.run)
    results_path = run_path / "results.jsonl" if run_path.is_dir() else run_path
    rows = read_jsonl(results_path)
    paper_summary = summarize_paper_run(rows)
    summary = {
        "num_instances": len(rows),
        "num_execution_success": sum(1 for row in rows if row.get("execution", {}).get("success")),
        "predicate_f1_P_ess": (paper_summary["predicates"].get("P_ess") or {}).get("f1"),
        "mean_essential_predicates": (paper_summary["predicates"].get("P_ess") or {}).get("mean_count"),
    }
    output = results_path.parent / "summary.recomputed.json"
    write_json(output, summary)
    write_json(results_path.parent / "paper_summary.recomputed.json", paper_summary)
    write_paper_tables(results_path.parent / "paper_tables.recomputed.md", paper_summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


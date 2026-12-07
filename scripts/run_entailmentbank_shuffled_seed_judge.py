#!/usr/bin/env python3
"""Run shuffled-order seed sensitivity for the EntailmentBank main judge.

Only the four main explanations (R_A, R_B, R_C, and R*) are judged. No
ablation file is read and no ablation candidate is sent to the judge. Outputs
are isolated under <run-dir>/shuffled_seed_judge_main/seed_<seed>/ and never
overwrite canonical run artifacts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.eligibility import is_statistics_eligible
from src.main import build_components
from src.utils.io import read_jsonl, read_yaml, write_json, write_jsonl

DEFAULT_RUN_DIR = PROJECT_ROOT / "outputs/runsF/5.6luna_juai_setpess/AB2_en200"
LABELS = ("R_A_direct", "R_B_code", "R_C_ast", "R_star_final")
DIMS = ("clarity", "completeness", "coherence", "faithfulness", "overall")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2003, 2026, 2027])
    parser.add_argument("--limit", type=int, default=None,
                        help="Optional eligible-row limit for a smoke test; omit for all 200.")
    parser.add_argument("--force", action="store_true",
                        help="Recompute a seed even if its complete output already exists.")
    parser.add_argument("--no-reuse-reported", action="store_true",
                        help="For seed 2026, call the judge instead of reusing main_results explanation_eval.")
    parser.add_argument("--official-openai", action="store_true",
                        help="Use https://api.openai.com/v1 with an isolated official-API cache/output tree.")
    parser.add_argument("--model", default=None,
                        help="Judge model override; official mode defaults to the run model (gpt-5.6-luna).")
    parser.add_argument("--api-base-url", default=None,
                        help="Advanced API base URL override. Do not use this with --official-openai.")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Cache override. Official mode otherwise uses outputs/cacheF/openai_official_seed_judge/<model>.")
    parser.add_argument("--output-name", default=None,
                        help="Output subdirectory override under the run directory.")
    parser.add_argument("--include-reported-2026", action="store_true",
                        help="Do not rerun seed 2026; merge its existing four-candidate main score into the final summary.")
    parser.add_argument("--include-unified-2026", action="store_true",
                        help="Do not rerun seed 2026; merge main scores from the existing 10-candidate unified_judge.jsonl.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print resolved provider/model/paths and estimated calls without judging.")
    return parser.parse_args()

def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

def reusable_reported_rows(main_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reused = []
    for row in main_rows:
        scores = row.get("explanation_eval") or {}
        if any(label not in scores for label in LABELS):
            raise ValueError(f"Incomplete reported main judge scores for id={row.get('id')}")
        reused.append({
            "id": row.get("id"), "dataset": row.get("dataset"),
            "execution": {"success": True}, "statistics_eligible": True,
            "explanation_eval": {label: deepcopy(scores[label]) for label in LABELS},
            "candidate_count": 4, "reused_from": "main_results.jsonl:explanation_eval",
        })
    return reused

def reusable_unified_2026_rows(run_dir: Path, expected_ids: set[str]) -> list[dict[str, Any]]:
    path = run_dir / "unified_judge.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing existing unified judge file: {path}")
    rows = []
    for row in read_jsonl(path):
        row_id = str(row.get("id"))
        if row_id not in expected_ids:
            continue
        scores = row.get("main_explanation_eval") or {}
        if any(label not in scores for label in LABELS):
            raise ValueError(f"Incomplete unified main scores for id={row_id}")
        rows.append({
            "id": row.get("id"), "dataset": row.get("dataset"),
            "execution": {"success": True}, "statistics_eligible": True,
            "explanation_eval": {label: deepcopy(scores[label]) for label in LABELS},
            "candidate_count": 4,
            "source_panel_candidate_count": row.get("candidate_count", 10),
            "reused_from": "unified_judge.jsonl:main_explanation_eval",
        })
    if len(rows) != len(expected_ids):
        raise ValueError(f"Expected {len(expected_ids)} unified rows, found {len(rows)}")
    return rows

def judge_main_row(row: dict[str, Any], judge: Any) -> dict[str, Any]:
    scores = judge.evaluate_all(
        str(row.get("question", "")), str(row.get("R_A", "")),
        str(row.get("R_B", "")), str(row.get("R_C", "")),
        str(row.get("R_star", "")), row.get("gold_answer"), row.get("gold_reasoning"),
    )
    return {
        "id": row.get("id"), "dataset": row.get("dataset"),
        "execution": {"success": True}, "statistics_eligible": True,
        "explanation_eval": scores, "candidate_count": 4,
    }

def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    main = {}
    for label in LABELS:
        items = [((row.get("explanation_eval") or {}).get(label) or {}).get("scores") or {}
                 for row in rows]
        main[label] = {
            "mean_scores": {dim: mean(float(item[dim]) for item in items if dim in item)
                            for dim in DIMS},
            "num_scored": len(items), "judge_scale": "0-100",
        }
    return {"num_instances": len(rows), "candidate_count": 4, "main": main}

def seed_metrics(seed: int, summary: dict[str, Any]) -> dict[str, Any]:
    main = summary.get("main") or {}
    ra = ((main.get("R_A_direct") or {}).get("mean_scores") or {}).get("overall")
    rs = ((main.get("R_star_final") or {}).get("mean_scores") or {}).get("overall")
    return {"seed": seed, "n": summary.get("num_instances", 0),
            "ra_overall": ra, "rstar_overall": rs,
            "rstar_minus_ra": float(rs) - float(ra) if ra is not None and rs is not None else None,
            "source": "generated_seed_run"}

def write_tables(path: Path, summary: dict[str, Any]) -> None:
    lines = ["# EntailmentBank Main-Experiment Judge Scores", "",
             "| Explanation | Clarity | Completeness | Coherence | Faithfulness | Overall | n |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label in LABELS:
        item = summary["main"][label]; scores = item["mean_scores"]
        lines.append(f"| {label} | {scores['clarity']:.3f} | {scores['completeness']:.3f} | "
                     f"{scores['coherence']:.3f} | {scores['faithfulness']:.3f} | "
                     f"{scores['overall']:.3f} | {item['num_scored']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def write_seed_summary(root: Path, metrics: list[dict[str, Any]]) -> None:
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8")) if (root / "run_manifest.json").exists() else {}
    write_json(root / "shuffled_seed_judge_summary.json", {
        "scope": "EntailmentBank main four-candidate anonymous judge panel",
        "provider": manifest.get("provider"), "model": manifest.get("model"),
        "api_base_url": manifest.get("api_base_url"),
        "candidate_labels": list(LABELS), "includes_ablation": False,
        "randomize_order": True, "random_order_repeats": 1, "seeds": metrics,
    })
    lines = ["# EntailmentBank Main-Judge Shuffled-Seed Sensitivity", "",
             "| Seed | n | RA Overall | R* Overall | R* - RA | Source |", "|---:|---:|---:|---:|---:|---|"]
    fmt = lambda x: "--" if x is None else f"{float(x):.3f}"
    for item in metrics:
        lines.append(f"| {item['seed']} | {item['n']} | {fmt(item['ra_overall'])} | "
                     f"{fmt(item['rstar_overall'])} | {fmt(item['rstar_minus_ra'])} | {item.get('source', '--')} |")
    (root / "shuffled_seed_judge_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def safe_slug(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)

def main() -> None:
    # Prompt/config paths in the pipeline are project-root relative. Make the
    # script independent of the caller's current working directory.
    os.chdir(PROJECT_ROOT)
    args = parse_args(); run_dir = args.run_dir.resolve()
    if args.official_openai and args.api_base_url:
        raise ValueError("Use --official-openai or --api-base-url, not both.")
    if args.include_reported_2026 and args.include_unified_2026:
        raise ValueError("Choose only one 2026 merge source.")
    config = read_yaml(run_dir / "config.yaml")
    llm_cfg = config.setdefault("llm", {})
    if args.model:
        llm_cfg["model"] = args.model
    model = str(llm_cfg.get("model") or "gpt-5.6-luna")
    provider = "openai_official" if args.official_openai else "configured_provider"
    if args.official_openai:
        llm_cfg["base_url"] = "https://api.openai.com/v1"
        llm_cfg["cache_dir"] = str(
            (args.cache_dir or (PROJECT_ROOT / "outputs/cacheF/openai_official_seed_judge" / safe_slug(model))).resolve()
        )
    else:
        if args.api_base_url:
            llm_cfg["base_url"] = args.api_base_url
            provider = "custom_override"
        if args.cache_dir:
            llm_cfg["cache_dir"] = str(args.cache_dir.resolve())
    base_url = str(llm_cfg.get("base_url") or "https://api.openai.com/v1").rstrip("/")
    main_rows = [row for row in read_jsonl(run_dir / "main_results.jsonl")
                 if is_statistics_eligible(row)]
    if args.limit is not None:
        if args.limit <= 0: raise ValueError("--limit must be positive")
        main_rows = main_rows[:args.limit]
    default_output = (f"shuffled_seed_judge_main_openai_{safe_slug(model)}"
                      if args.official_openai else "shuffled_seed_judge_main")
    root = run_dir / (args.output_name or default_output)
    print(f"provider={provider}")
    print(f"model={model}")
    print(f"api_base_url={base_url}")
    print(f"cache_dir={llm_cfg.get('cache_dir')}")
    print(f"output_dir={root}")
    merge_existing_2026 = args.include_reported_2026 or args.include_unified_2026
    run_seeds = [seed for seed in args.seeds if not (merge_existing_2026 and seed == 2026)]
    print(f"requested_seeds={args.seeds}; seeds_to_call={run_seeds}; rows_per_seed={len(main_rows)}")
    if args.include_reported_2026:
        print("reported_seed_2026=merge_only_from_main_results; api_calls_for_2026=0")
    if args.include_unified_2026:
        print("reported_seed_2026=merge_only_from_unified_judge_10_candidate_panel; api_calls_for_2026=0")
    if args.dry_run:
        print(f"dry_run=true; maximum_new_judge_calls={len(run_seeds) * len(main_rows)}")
        return
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "run_manifest.json", {
        "provider": provider, "model": model, "api_base_url": base_url,
        "cache_dir": llm_cfg.get("cache_dir"), "seeds_requested": args.seeds,
        "seeds_called": run_seeds, "include_reported_2026": args.include_reported_2026,
        "include_unified_2026": args.include_unified_2026,
        "rows_per_seed": len(main_rows), "includes_ablation": False,
    })
    current_metrics = []
    for seed in run_seeds:
        seed_dir = root / f"seed_{seed}"; output = seed_dir / "main_judge.jsonl"
        expected = len(main_rows); rows: list[dict[str, Any]] = []
        can_reuse = (seed == 2026 and not args.no_reuse_reported and
                     not args.official_openai and not args.api_base_url and
                     not args.model and args.limit is None)
        if can_reuse and not args.force:
            rows = reusable_reported_rows(main_rows)
            print(f"[seed {seed}] reusing four-candidate main_results explanation_eval ({len(rows)} rows)", flush=True)
        elif output.exists() and not args.force:
            rows = read_jsonl(output)
            print(f"[seed {seed}] {'complete' if len(rows)==expected else 'resuming'} {len(rows)}/{expected}", flush=True)
        if args.force and output.exists(): output.unlink(); rows = []
        completed = {str(row.get("id")) for row in rows}
        if len(rows) != expected:
            cfg = deepcopy(config); cfg.setdefault("judge", {})
            cfg["judge"].update({"randomize_order": True, "random_order_repeats": 1,
                                 "random_order_seed": seed})
            components = build_components(cfg, token_saturation_path=seed_dir / "token_saturation.jsonl")
            for index, row in enumerate(main_rows, 1):
                row_id = str(row.get("id"))
                if row_id in completed: continue
                llm = components.get("llm")
                if hasattr(llm, "set_request_context"):
                    llm.set_request_context(instance_id=row_id, dataset=str(row.get("dataset", "")),
                                            pipeline_stage=f"judge_main_seed_{seed}")
                judged = judge_main_row(row, components["judge"])
                append_jsonl(output, judged); rows.append(judged)
                print(f"[seed {seed}] {index}/{expected} id={row_id}", flush=True)
        if len(rows) != expected:
            raise RuntimeError(f"Seed {seed}: expected {expected} rows, found {len(rows)}")
        seed_dir.mkdir(parents=True, exist_ok=True)
        if can_reuse: write_jsonl(output, rows)
        summary = summarize(rows)
        write_json(seed_dir / "paper_summary_main_judge.json", summary)
        write_tables(seed_dir / "paper_tables_main_judge.md", summary)
        current_metrics.append(seed_metrics(seed, summary))
    by_seed = {int(item["seed"]): item for item in current_metrics}
    for path in root.glob("seed_*/paper_summary_main_judge.json"):
        try:
            seed = int(path.parent.name.removeprefix("seed_"))
            if seed not in by_seed:
                by_seed[seed] = seed_metrics(seed, json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    if args.include_reported_2026:
        reported = seed_metrics(2026, summarize(reusable_reported_rows(main_rows)))
        reported["source"] = "existing_main_results_2026_no_api"
        by_seed[2026] = reported
    if args.include_unified_2026:
        expected_ids = {str(row.get("id")) for row in main_rows}
        unified = seed_metrics(2026, summarize(reusable_unified_2026_rows(run_dir, expected_ids)))
        unified["source"] = "existing_unified_2026_10_candidate_panel_no_api"
        # Explicitly prefer the untouched unified baseline over any old
        # official seed_2026 directory in this output tree.
        by_seed[2026] = unified
    write_seed_summary(root, [by_seed[seed] for seed in sorted(by_seed)])
    print(f"Saved main-only seed sensitivity artifacts to {root}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.evaluation.controlled_source_comparison import (
    CONDITIONS,
    ControlledSourceGenerator,
    coverage_rows,
    generate_rows,
    judge_rows,
    load_importance_annotations,
    summarize_controlled_comparison,
    write_controlled_outputs,
)
from src.evaluation.explanation_judge import ExplanationJudge
from src.evaluation.gold_coverage import GoldCoverageJudge
from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.utils.io import read_jsonl, read_yaml, write_yaml


LOGGER = logging.getLogger("controlled_source_comparison")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the controlled planning-source comparison.")
    parser.add_argument("--config", default="configs/controlled_entailmentbank.yaml")
    parser.add_argument("--stage", choices=("generate", "judge", "coverage", "summarize", "all"), default="all")
    parser.add_argument("--run-name")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-mock", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = read_yaml(args.config)
    conditions = list(args.conditions or config.get("conditions") or ["selected", "specification", "no_source"])
    if len(conditions) < 2 or len(set(conditions)) != len(conditions):
        raise ValueError("Provide at least two distinct controlled conditions.")
    source_run = Path(config["source_run"])
    run_name = args.run_name or str(config.get("run_name") or "controlled_source_comparison")
    run_dir = Path(config.get("output_dir", "outputs/controlled")) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    llm = _build_llm(config, run_dir)
    if not llm.api_key and not args.allow_mock:
        raise RuntimeError("OPENAI_API_KEY is unavailable. Export it before running this experiment.")
    if not llm.api_key and args.allow_mock:
        llm.mock = True
    main_prompts = PromptLibrary(config.get("prompt_path", "configs/prompts.yaml"))
    controlled_prompts = PromptLibrary(config.get("controlled_prompt_path", "configs/prompts_controlled_source.yaml"))
    generator = ControlledSourceGenerator(llm, controlled_prompts)
    judge = ExplanationJudge(llm, main_prompts, config.get("judge", {}))
    coverage_judge = GoldCoverageJudge(llm, main_prompts, config.get("gold_coverage", {}))

    source_rows = [row for row in read_jsonl(source_run / "results.jsonl") if row.get("statistics_eligible") is True]
    if args.limit is not None:
        source_rows = source_rows[: max(0, args.limit)]
    if not source_rows:
        raise RuntimeError(f"No statistics-eligible source rows found in {source_run}")

    run_config = {
        **config,
        "source_run": str(source_run),
        "run_name": run_name,
        "conditions": conditions,
        "limit": args.limit,
        "stage": args.stage,
    }
    write_yaml(run_dir / "config.yaml", run_config)
    generation_path = run_dir / "generation.jsonl"
    judge_path = run_dir / "judge.jsonl"
    coverage_path = run_dir / "coverage.jsonl"

    if args.stage in {"generate", "all"}:
        LOGGER.info("Generating %d instances for conditions: %s", len(source_rows), ", ".join(conditions))
        generation = generate_rows(source_rows, generator, conditions, generation_path, resume=args.resume)
    else:
        generation = read_jsonl(generation_path)
    if args.stage in {"judge", "all"}:
        LOGGER.info("Judging matched controlled outputs")
        judged = judge_rows(generation, judge, conditions, judge_path, resume=args.resume)
    else:
        judged = read_jsonl(judge_path) if judge_path.exists() else []
    if args.stage in {"coverage", "all"}:
        LOGGER.info("Evaluating gold-predicate coverage")
        covered = coverage_rows(
            generation,
            coverage_judge,
            conditions,
            coverage_path,
            importance_by_id=load_importance_annotations(source_run),
            resume=args.resume,
        )
    else:
        covered = read_jsonl(coverage_path) if coverage_path.exists() else []
    if args.stage in {"summarize", "all"}:
        summary = summarize_controlled_comparison(
            generation,
            judged,
            covered,
            conditions,
            {**config.get("gold_coverage", {}), **config.get("judge", {})},
        )
        write_controlled_outputs(run_dir, summary)
        LOGGER.info("Wrote controlled comparison to %s", run_dir)


def _build_llm(config: dict[str, Any], run_dir: Path) -> LLMClient:
    llm_cfg = config.get("llm") or {}
    return LLMClient(
        model=llm_cfg.get("model"),
        base_url=llm_cfg.get("base_url"),
        api_key=llm_cfg.get("api_key"),
        cache_dir=llm_cfg.get("cache_dir", "outputs/cache"),
        mock=config.get("mock_llm"),
        default_max_tokens=int(llm_cfg.get("max_tokens", 8192)),
        empty_response_retries=int(llm_cfg.get("empty_response_retries", 2)),
        request_timeout_seconds=float(llm_cfg.get("request_timeout_seconds", 180)),
        transport_retries=int(llm_cfg.get("transport_retries", 2)),
        retry_backoff_seconds=float(llm_cfg.get("retry_backoff_seconds", 1.0)),
        reasoning_effort=llm_cfg.get("reasoning_effort"),
        saturation_log_path=run_dir / "token_saturation.jsonl",
    )


if __name__ == "__main__":
    main()

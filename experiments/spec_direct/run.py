"""Run a specification-direct baseline against frozen EntailmentBank R* outputs."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any

from scripts.evaluate_ra_rstar_answer_accuracy import (
    Decision,
    extract_binary_label,
    normalize,
    open_answer_decision,
)
from src.evaluation.explanation_length import word_count
from src.evaluation.gold_coverage import GoldCoverageJudge, attach_importance_annotation_to_coverage
from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.utils.hashing import stable_hash
from src.utils.io import read_jsonl, read_yaml, write_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
LABELS = ("R_star_frozen", "Spec_direct")
DIMENSIONS = ("clarity", "completeness", "coherence", "faithfulness")
COVERAGE_METRICS = ("gold_coverage", "weighted_gold_coverage", "critical_predicate_recall")
ANSWER_KINDS = ("entailment", "musique", "hover", "proofwriter")
DATASET_NAMES = ("entailmentbank", "musique_4hop", "hover", "proofwriter")
LOGGER = logging.getLogger(__name__)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def load_source(config: dict[str, Any], limit: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if limit <= 0:
        raise ValueError("--limit must be positive")
    source_path = project_path(config["source_results"])
    rows = [row for row in read_jsonl(source_path) if row.get("statistics_eligible") is True][:limit]
    if len(rows) != limit:
        raise ValueError(f"Expected {limit} eligible rows in {source_path}; found {len(rows)}")
    ids = [str(row.get("id")) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Source rows have duplicate IDs")
    source_by_id = {str(row["id"]): row for row in rows}
    for row in rows:
        spec = row.get("code_reasoning_spec")
        if not isinstance(spec, dict) or not isinstance(spec.get("ordered_steps"), list):
            raise ValueError(f"Missing structured specification: {row.get('id')}")
        if not str(spec.get("proposed_answer") or "").strip():
            raise ValueError(f"Missing proposed answer: {row.get('id')}")
        if not str(row.get("R_star") or "").strip():
            raise ValueError(f"Missing frozen R*: {row.get('id')}")
        if not row.get("P_gold"):
            raise ValueError(f"Missing P_gold: {row.get('id')}")
    coverage_path = project_path(config["source_coverage"])
    coverage = {str(row.get("id")): row for row in read_jsonl(coverage_path)}
    for row_id in ids:
        annotation = (coverage.get(row_id) or {}).get("P_gold_importance") or {}
        if annotation.get("status") != "ok":
            raise ValueError(f"Missing valid frozen importance annotation: {row_id}")
        expected = {str(predicate["id"]) for predicate in source_by_id[row_id]["P_gold"]}
        if set(annotation.get("weights") or {}) != expected:
            raise ValueError(f"Frozen importance weights do not match P_gold: {row_id}")
    return rows, coverage


def generation_fingerprint(row: dict[str, Any], prompt: str, llm: LLMClient, temperature: float) -> str:
    return stable_hash({
        "question": row["question"],
        "specification": row["code_reasoning_spec"],
        "prompt": prompt,
        "model": llm.model,
        "base_url": llm.base_url,
        "temperature": temperature,
        "max_tokens": llm.default_max_tokens,
    })


def generate_rows(
    source: list[dict[str, Any]], llm: LLMClient, prompts: PromptLibrary,
    temperature: float, path: Path, resume: bool,
) -> list[dict[str, Any]]:
    previous = {str(item["id"]): item for item in read_jsonl(path)} if resume and path.exists() else {}
    output: list[dict[str, Any]] = []
    for index, row in enumerate(source, 1):
        row_id = str(row["id"])
        prompt = prompts.format(
            "spec_direct_generate",
            question=row["question"],
            specification=json.dumps(row["code_reasoning_spec"], ensure_ascii=False, indent=2),
        )
        fingerprint = generation_fingerprint(row, prompt, llm, temperature)
        prior = previous.get(row_id) or {}
        if prior.get("status") == "complete" and prior.get("fingerprint") == fingerprint:
            result = prior
        else:
            llm.set_request_context(instance_id=row_id, pipeline_stage="spec_direct_generate")
            try:
                explanation = llm.generate(prompt, temperature=temperature).strip()
                if not explanation:
                    raise ValueError("Empty explanation")
                result = {
                    "id": row_id, "status": "complete", "fingerprint": fingerprint,
                    "specification": row["code_reasoning_spec"],
                    "proposed_answer": row["code_reasoning_spec"]["proposed_answer"],
                    "explanation": explanation,
                }
            except Exception as exc:
                result = {"id": row_id, "status": "failed", "fingerprint": fingerprint,
                          "error": f"{type(exc).__name__}: {exc}"}
                LOGGER.exception("Generation failed: %s", row_id)
        output.append(result)
        save_jsonl(path, output)
        LOGGER.info("Generation %d/%d %s %s", index, len(source), row_id, result["status"])
    return output


def strict_paired_judge(
    question: str, explanations: dict[str, str], llm: LLMClient,
    prompts: PromptLibrary, config: dict[str, Any], row_id: str,
) -> dict[str, Any]:
    repeats = max(1, int(config.get("random_order_repeats", 1)))
    retries = max(0, int(config.get("parse_retries", 1)))
    passes: list[dict[str, Any]] = []
    scores_by_label: dict[str, list[dict[str, float]]] = {label: [] for label in explanations}
    for pass_index in range(repeats):
        order = list(explanations)
        random.Random(stable_hash({"seed": config.get("random_order_seed", 2026),
                                   "id": row_id, "pass": pass_index})).shuffle(order)
        anonymous = {f"Explanation {i}": label for i, label in enumerate(order, 1)}
        blocks = "\n\n".join(f"[{anon}]\n{explanations[label]}" for anon, label in anonymous.items())
        prompt = prompts.format("llm_judge", question=question, explanations=blocks)
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                raw_text = llm.generate(prompt, temperature=0.0)
                payload = json.loads(raw_text)
                raw_scores = payload.get("scores") if isinstance(payload, dict) else None
                if not isinstance(raw_scores, dict) or set(raw_scores) != set(anonymous):
                    raise ValueError("Judge scores must contain exactly the anonymous labels")
                valid: dict[str, dict[str, float]] = {}
                for anon, label in anonymous.items():
                    candidate = raw_scores[anon]
                    if not isinstance(candidate, dict) or any(dim not in candidate for dim in DIMENSIONS):
                        raise ValueError(f"Judge scores missing dimensions for {anon}")
                    values = {dim: candidate[dim] for dim in DIMENSIONS}
                    if any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(value) or not 0 <= value <= 100
                           for value in values.values()):
                        raise ValueError(f"Judge scores out of range for {anon}")
                    valid[label] = {dim: float(values[dim]) for dim in DIMENSIONS}
                for label, values in valid.items():
                    scores_by_label[label].append(values)
                passes.append({"anonymous_order": anonymous, "raw_response": raw_text})
                break
            except Exception as exc:
                last_error = exc
                llm.invalidate_cache(prompt, temperature=0.0)
        else:
            raise RuntimeError(f"Judge pass {pass_index} failed: {last_error}")
    scores = {}
    for label, items in scores_by_label.items():
        values = {dim: mean(item[dim] for item in items) for dim in DIMENSIONS}
        values["overall"] = mean(values.values())
        scores[label] = values
    return {"scores": scores, "passes": passes}


def judge_rows(
    source: list[dict[str, Any]], generation: list[dict[str, Any]], llm: LLMClient,
    prompts: PromptLibrary, config: dict[str, Any], path: Path, resume: bool,
) -> list[dict[str, Any]]:
    generated = {str(item["id"]): item for item in generation}
    previous = {str(item["id"]): item for item in read_jsonl(path)} if resume and path.exists() else {}
    output: list[dict[str, Any]] = []
    for index, row in enumerate(source, 1):
        row_id = str(row["id"])
        item = generated.get(row_id) or {}
        if item.get("status") != "complete":
            result = {"id": row_id, "status": "not_generated"}
        else:
            explanations = {"R_star_frozen": row["R_star"], "Spec_direct": item["explanation"]}
            fingerprint = stable_hash({"question": row["question"], "explanations": explanations,
                                       "rubric": prompts.templates["llm_judge"], "config": config,
                                       "model": llm.model, "base_url": llm.base_url})
            prior = previous.get(row_id) or {}
            if prior.get("status") == "complete" and prior.get("fingerprint") == fingerprint:
                result = prior
            else:
                llm.set_request_context(instance_id=row_id, pipeline_stage="spec_direct_judge")
                try:
                    assessed = strict_paired_judge(row["question"], explanations, llm, prompts, config, row_id)
                    result = {"id": row_id, "status": "complete", "fingerprint": fingerprint, **assessed}
                except Exception as exc:
                    result = {"id": row_id, "status": "failed", "fingerprint": fingerprint,
                              "error": f"{type(exc).__name__}: {exc}"}
                    LOGGER.exception("Judge failed: %s", row_id)
        output.append(result)
        save_jsonl(path, output)
        LOGGER.info("Judge %d/%d %s %s", index, len(source), row_id, result["status"])
    return output


def coverage_rows(
    source: list[dict[str, Any]], generation: list[dict[str, Any]],
    source_coverage: dict[str, dict[str, Any]], llm: LLMClient,
    prompts: PromptLibrary, config: dict[str, Any], path: Path, resume: bool,
) -> list[dict[str, Any]]:
    generated = {str(item["id"]): item for item in generation}
    previous = {str(item["id"]): item for item in read_jsonl(path)} if resume and path.exists() else {}
    coverage_judge = GoldCoverageJudge(llm, prompts, config)
    output: list[dict[str, Any]] = []
    for index, row in enumerate(source, 1):
        row_id = str(row["id"])
        item = generated.get(row_id) or {}
        if item.get("status") != "complete":
            result = {"id": row_id, "status": "not_generated"}
        else:
            explanations = {"R_star_frozen": row["R_star"], "Spec_direct": item["explanation"]}
            annotation = source_coverage[row_id]["P_gold_importance"]
            fingerprint = stable_hash({"question": row["question"], "explanations": explanations,
                                       "gold": row["P_gold"], "weights": annotation,
                                       "rubric": prompts.templates["gold_predicate_coverage"],
                                       "config": config, "model": llm.model, "base_url": llm.base_url})
            prior = previous.get(row_id) or {}
            if prior.get("status") == "complete" and prior.get("fingerprint") == fingerprint:
                result = prior
            else:
                llm.set_request_context(instance_id=row_id, pipeline_stage="spec_direct_coverage")
                try:
                    assessed = coverage_judge.evaluate(row["question"], row["P_gold"], explanations)
                    if assessed.get("evaluation_status") != "ok":
                        raise RuntimeError(f"Invalid coverage result: {assessed.get('judge_errors')}")
                    assessed = attach_importance_annotation_to_coverage(assessed, annotation)
                    result = {"id": row_id, "status": "complete", "fingerprint": fingerprint, **assessed}
                except Exception as exc:
                    result = {"id": row_id, "status": "failed", "fingerprint": fingerprint,
                              "error": f"{type(exc).__name__}: {exc}"}
                    LOGGER.exception("Coverage failed: %s", row_id)
        output.append(result)
        save_jsonl(path, output)
        LOGGER.info("Coverage %d/%d %s %s", index, len(source), row_id, result["status"])
    return output


def paired_summary(deltas: list[float], bootstrap_samples: int, permutation_samples: int, seed: int) -> dict[str, Any]:
    if not deltas:
        return {"n": 0, "mean_delta": None, "bootstrap_95_ci": [None, None],
                "paired_randomization_p": None, "wins": 0, "ties": 0, "losses": 0}
    rng = random.Random(seed)
    observed = mean(deltas)
    boot = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(bootstrap_samples))
    extreme = 0
    for _ in range(permutation_samples):
        randomized = mean(value if rng.random() < 0.5 else -value for value in deltas)
        extreme += abs(randomized) >= abs(observed)
    return {
        "n": len(deltas), "mean_delta": observed,
        "bootstrap_95_ci": [boot[int(0.025 * (len(boot) - 1))], boot[int(0.975 * (len(boot) - 1))]],
        "paired_randomization_p": (extreme + 1) / (permutation_samples + 1),
        "wins": sum(value > 1e-12 for value in deltas),
        "ties": sum(abs(value) <= 1e-12 for value in deltas),
        "losses": sum(value < -1e-12 for value in deltas),
    }


def answer_decision(value: Any, target: Any, answer_kind: str, *, explanation: bool = False) -> Decision:
    if answer_kind in {"entailment", "musique"}:
        threshold = 0.50 if answer_kind == "entailment" else 0.80
        return open_answer_decision(value, target, threshold)
    if answer_kind not in {"hover", "proofwriter"}:
        raise ValueError(f"Unknown answer kind: {answer_kind}")
    label = extract_binary_label(value, answer_kind, prefer_tail=True) if explanation else normalize(value)
    target_label = normalize(target)
    allowed = {"supported", "not supported"} if answer_kind == "hover" else {"true", "false"}
    if label not in allowed or target_label not in allowed:
        return Decision(False, "missing_binary_label", extracted_answer=label if label in allowed else None)
    return Decision(label == target_label, "final_binary_verdict" if explanation else "structured_binary_answer",
                    extracted_answer=label)


def summarize(
    source: list[dict[str, Any]], generation: list[dict[str, Any]],
    judged: list[dict[str, Any]], covered: list[dict[str, Any]], statistics: dict[str, Any],
    provenance: dict[str, Any] | None = None,
    answer_kind: str = "entailment",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    generated_by_id = {str(item["id"]): item for item in generation}
    judged_by_id = {str(item["id"]): item for item in judged}
    covered_by_id = {str(item["id"]): item for item in covered}
    details: list[dict[str, Any]] = []
    for row in source:
        row_id = str(row["id"])
        generation_row = generated_by_id.get(row_id) or {}
        judge_row = judged_by_id.get(row_id) or {}
        coverage_row = covered_by_id.get(row_id) or {}
        complete = generation_row.get("status") == judge_row.get("status") == coverage_row.get("status") == "complete"
        detail: dict[str, Any] = {"id": row_id, "paired_complete": complete,
                                  "generation_status": generation_row.get("status", "missing"),
                                  "judge_status": judge_row.get("status", "missing"),
                                  "coverage_status": coverage_row.get("status", "missing")}
        if complete:
            spec = row["code_reasoning_spec"]
            proposed = spec["proposed_answer"]
            program = (row.get("execution") or {}).get("answer")
            gold = row["gold_answer"]
            explanations = {"R_star_frozen": row["R_star"], "Spec_direct": generation_row["explanation"]}
            detail.update({
                "gold_answer": gold, "proposed_answer": proposed, "program_answer": program,
                "proposed_equals_program_normalized": normalize(proposed) == normalize(program),
                "proposed_gold_match": vars(answer_decision(proposed, gold, answer_kind)),
                "program_gold_match": vars(answer_decision(program, gold, answer_kind)),
                "scores": judge_row["scores"],
                "coverage": {label: coverage_row["candidate_coverage"][label] for label in LABELS},
                "answer_diagnostics": {
                    label: {"gold_match": vars(answer_decision(text, gold, answer_kind, explanation=True)),
                            "proposed_answer_adherence": vars(answer_decision(text, proposed, answer_kind,
                                                                                 explanation=True)),
                            "word_count": word_count(text)}
                    for label, text in explanations.items()
                },
            })
        details.append(detail)
    complete_rows = [item for item in details if item["paired_complete"]]
    b = max(100, int(statistics.get("bootstrap_samples", 2000)))
    p = max(100, int(statistics.get("permutation_samples", 5000)))
    seed = int(statistics.get("seed", 2026))
    metrics = {}
    for dimension in (*DIMENSIONS, "overall"):
        pairs = [(item["scores"]["R_star_frozen"][dimension], item["scores"]["Spec_direct"][dimension])
                 for item in complete_rows]
        metrics[dimension] = {"R_star_frozen_mean": mean(a for a, _ in pairs) if pairs else None,
                              "Spec_direct_mean": mean(c for _, c in pairs) if pairs else None,
                              "R_star_minus_spec": paired_summary([a - c for a, c in pairs], b, p, seed)}
    for metric in COVERAGE_METRICS:
        pairs = [(item["coverage"]["R_star_frozen"].get(metric), item["coverage"]["Spec_direct"].get(metric))
                 for item in complete_rows]
        pairs = [(float(a), float(c)) for a, c in pairs if isinstance(a, (int, float))
                 and isinstance(c, (int, float))]
        metrics[metric] = {"R_star_frozen_mean": mean(a for a, _ in pairs) if pairs else None,
                           "Spec_direct_mean": mean(c for _, c in pairs) if pairs else None,
                           "R_star_minus_spec": paired_summary([a - c for a, c in pairs], b, p, seed)}
    answers = {}
    for label in LABELS:
        matches = [item["answer_diagnostics"][label]["gold_match"]["correct"] for item in complete_rows]
        words = [item["answer_diagnostics"][label]["word_count"] for item in complete_rows]
        answers[label] = {"gold_match_n": sum(matches), "gold_match_rate": mean(matches) * 100 if matches else None,
                          "mean_words": mean(words) if words else None}
    spec_matches = [item["proposed_gold_match"]["correct"] for item in complete_rows]
    program_matches = [item["program_gold_match"]["correct"] for item in complete_rows]
    summary = {
        "design": "frozen_R_star_vs_direct_from_saved_pre_code_specification",
        "caveat": "The saved specification was prompted as input to code generation. This is not an independently prompted natural-language planner; source selection is conditional on a completed original run.",
        "provenance": provenance or {},
        "answer_kind": answer_kind,
        "selection": {"eligible_source_rows": len(source), "paired_complete": len(complete_rows),
                      "generation_complete": sum((generated_by_id.get(str(row["id"])) or {}).get("status") == "complete" for row in source),
                      "judge_complete": sum((judged_by_id.get(str(row["id"])) or {}).get("status") == "complete" for row in source),
                      "coverage_complete": sum((covered_by_id.get(str(row["id"])) or {}).get("status") == "complete" for row in source)},
        "statistics": {"bootstrap_samples": b, "permutation_samples": p, "seed": seed},
        "call_structure": {
            "baseline_generation_calls_per_completed_instance": 1,
            "judge_passes_configured": None,
            "coverage_passes_configured": None,
            "actual_api_calls_and_tokens": "not recorded by the shared LLM client; cache hits and transport retries may change actual calls",
        },
        "metrics": metrics,
        "answers": {**answers,
                    "proposed_gold_match_n": sum(spec_matches),
                    "program_gold_match_n": sum(program_matches),
                    "proposed_equals_program_normalized_n": sum(item["proposed_equals_program_normalized"] for item in complete_rows),
                    "answer_match_note": (
                        "Lenient open-answer diagnostic: normalized target substring or Porter-stem content recall "
                        f">= {0.50 if answer_kind == 'entailment' else 0.80}; not official exact match."
                        if answer_kind in {"entailment", "musique"} else
                        "Deterministic final English verdict diagnostic; non-English or implicit verdicts may be missed."
                    )},
    }
    return summary, details


def render_table(summary: dict[str, Any]) -> str:
    def fmt(value: Any) -> str:
        return "n/a" if value is None else f"{float(value):.2f}"

    lines = ["# Specification-Direct Baseline", "",
             "The baseline reads only the original task and saved pre-code specification. The frozen R* is rejudged in the same anonymous panel; neither generation branch sees gold annotations.",
             "", f"Paired complete: {summary['selection']['paired_complete']}/{summary['selection']['eligible_source_rows']}",
             "", "| Metric | Frozen R* | Spec-direct | R* - Spec | 95% paired CI | n |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, item in summary["metrics"].items():
        paired = item["R_star_minus_spec"]
        lo, hi = paired["bootstrap_95_ci"]
        lines.append(f"| {name} | {fmt(item['R_star_frozen_mean'])} | {fmt(item['Spec_direct_mean'])} | "
                     f"{fmt(paired['mean_delta'])} | [{fmt(lo)}, {fmt(hi)}] | {paired['n']} |")
    lines.extend(["", "| Answer diagnostic | Frozen R* | Spec-direct |", "|---|---:|---:|",
                  f"| Gold match rate | {fmt(summary['answers']['R_star_frozen']['gold_match_rate'])}% | {fmt(summary['answers']['Spec_direct']['gold_match_rate'])}% |",
                  f"| Mean words | {fmt(summary['answers']['R_star_frozen']['mean_words'])} | {fmt(summary['answers']['Spec_direct']['mean_words'])} |",
                  "", "This comparison does not equalize upstream model-call budgets. The specification was originally generated for code compilation, so this is a specification-direct baseline, not an independently prompted code-free planner.",
                  "The R* text is frozen from the source run. If its API provider differs from the new generation provider, this is a cross-provider post-hoc comparison, not a same-provider causal replication.", ""])
    return "\n".join(lines)


def build_llm(config: dict[str, Any], run_dir: Path) -> LLMClient:
    settings = config["llm"]
    return LLMClient(
        model=settings["model"], base_url=settings["base_url"],
        cache_dir=project_path(settings["cache_dir"]), mock=False,
        default_max_tokens=int(settings.get("max_tokens", 8192)),
        empty_response_retries=int(settings.get("empty_response_retries", 2)),
        request_timeout_seconds=float(settings.get("request_timeout_seconds", 180)),
        transport_retries=int(settings.get("transport_retries", 2)),
        retry_backoff_seconds=float(settings.get("retry_backoff_seconds", 1.0)),
        saturation_log_path=run_dir / "token_saturation.jsonl",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/spec_direct/config.yaml")
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="entailmentbank")
    parser.add_argument("--stage", choices=("validate", "generate", "judge", "coverage", "summarize", "all"), default="all")
    parser.add_argument("--run-name")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = read_yaml(project_path(args.config))
    dataset = (config.get("datasets") or {}).get(args.dataset)
    if not isinstance(dataset, dict):
        raise ValueError(f"No source configuration for dataset {args.dataset}")
    if dataset.get("answer_kind") not in ANSWER_KINDS:
        raise ValueError(f"Unknown answer kind for dataset {args.dataset}")
    run_name = args.run_name or dataset.get("run_name", f"{args.dataset}_200")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(run_name)):
        raise ValueError("Run name may contain only letters, digits, underscore, hyphen, and period")
    source, original_coverage = load_source(dataset, args.limit)
    if args.stage == "validate":
        print(f"Validated {args.dataset}: {len(source)} eligible rows, pre-code specifications, frozen R*, P_gold, and importance weights.")
        return
    run_dir = EXPERIMENT_DIR / "runs" / str(run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "run.log")])
    source_results = str(project_path(dataset["source_results"]))
    snapshot_path = run_dir / "config.json"
    if snapshot_path.exists():
        previous = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if previous.get("source_results") != source_results or previous.get("dataset", args.dataset) != args.dataset:
            raise ValueError("Run name already belongs to a different dataset/source; choose another --run-name")
    safe_config = {**config, "llm": {key: value for key, value in config["llm"].items()
                                    if key not in {"api_key", "authorization"}}}
    write_json(snapshot_path, {**safe_config, "dataset": args.dataset, "limit": args.limit,
                               "source_results": source_results,
                               "source_coverage": str(project_path(dataset["source_coverage"]))})
    source_config_path = project_path(dataset["source_results"]).parent / "config.yaml"
    source_config = read_yaml(source_config_path) if source_config_path.exists() else {}
    source_llm = source_config.get("llm") or {}
    provenance = {
        "dataset": args.dataset,
        "source_results": source_results,
        "source_model": source_llm.get("model"),
        "source_base_url": source_llm.get("base_url"),
        "baseline_model": config["llm"]["model"],
        "baseline_base_url": config["llm"]["base_url"],
        "same_provider_endpoint": source_llm.get("base_url") == config["llm"]["base_url"],
    }
    if not provenance["same_provider_endpoint"]:
        LOGGER.warning("Frozen R* source endpoint differs from the new baseline endpoint; report this limitation.")
    llm = build_llm(config, run_dir)
    if args.stage in {"generate", "judge", "coverage", "all"} and not llm.api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; no mock responses are permitted")
    generation_prompts = PromptLibrary(project_path(config["prompt_path"]))
    evaluation_prompts = PromptLibrary(project_path(config["evaluation_prompt_path"]))
    generation_path = run_dir / "generation.jsonl"
    judge_path = run_dir / "judge.jsonl"
    coverage_path = run_dir / "coverage.jsonl"
    if args.stage in {"generate", "all"}:
        generation = generate_rows(source, llm, generation_prompts,
                                   float(config["llm"].get("temperature", 0.0)), generation_path, args.resume)
    else:
        generation = read_jsonl(generation_path)
    judged = []
    if args.stage in {"judge", "all"}:
        judged = judge_rows(source, generation, llm, evaluation_prompts, config.get("judge") or {}, judge_path, args.resume)
    elif judge_path.exists():
        judged = read_jsonl(judge_path)
    covered = []
    if args.stage in {"coverage", "all"}:
        covered = coverage_rows(source, generation, original_coverage, llm, evaluation_prompts,
                                config.get("gold_coverage") or {}, coverage_path, args.resume)
    elif coverage_path.exists():
        covered = read_jsonl(coverage_path)
    if args.stage in {"summarize", "all"}:
        summary, details = summarize(source, generation, judged, covered,
                                     config.get("statistics") or {}, provenance, dataset["answer_kind"])
        summary["call_structure"]["judge_passes_configured"] = max(1, int((config.get("judge") or {}).get("random_order_repeats", 1)))
        summary["call_structure"]["coverage_passes_configured"] = max(1, int((config.get("gold_coverage") or {}).get("random_order_repeats", 1)))
        write_json(run_dir / "summary.json", summary)
        save_jsonl(run_dir / "paired_results.jsonl", details)
        (run_dir / "table.md").write_text(render_table(summary), encoding="utf-8")
        LOGGER.info("Paired complete: %d/%d; outputs: %s", summary["selection"]["paired_complete"], len(source), run_dir)


if __name__ == "__main__":
    main()

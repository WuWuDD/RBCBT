import argparse
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from src.codegen.executor import ExecutionResult, execute_code
from src.codegen.generator import CodeGenerator
from src.datasets.entailmentbank import EntailmentBankDataset
from src.datasets.gold_predicates import build_p_gold, build_p_gold_from_raw, is_canonical_p_gold
from src.datasets.proofwriter import ProofWriterDataset
from src.datasets.prontoqa import PrOntoQADataset
from src.datasets.pfolio import PFolioDataset
from src.datasets.multihiertt import MultiHierttDataset
from src.datasets.musique import MuSiQueDataset
from src.datasets.meqa import MEQADataset
from src.datasets.cladder import CLadderDataset
from src.datasets.math_dataset import MathDataset
from src.datasets.r4c import R4CDataset
from src.datasets.two_wiki import TwoWikiDataset
from src.datasets.boardgameqa import BoardgameQADataset
from src.datasets.clutrr import CLUTRRDataset
from src.datasets.finqa import FinQADataset
from src.datasets.break_drop import BreakDropDataset
from src.datasets.hover import HoVerDataset
from src.datasets.feverous import FeverousDataset
from src.evaluation.ablation import generate_ablation_explanations, judge_ablation_explanations, run_ablation
from src.evaluation.ablation_coverage import (
    ablation_coverage_row,
    summarize_ablation_coverage_rows,
    write_ablation_coverage_tables,
)
from src.evaluation.eligibility import is_statistics_eligible
from src.evaluation.explanation_judge import ExplanationJudge
from src.evaluation.explanation_length import build_dataset_reference_explanation, explanation_length_row, refresh_explanation_length
from src.evaluation.gold_coverage import (
    GoldCoverageJudge,
    GoldPredicateImportanceAnnotator,
    attach_importance_to_coverage,
    coverage_has_importance_annotation,
    coverage_has_all_candidates,
    coverage_row,
    summarize_gold_coverage_rows,
    write_gold_coverage_tables,
)
from src.evaluation.predicate_eval import evaluate_predicate_sets
from src.evaluation.paper_metrics import (
    summarize_paper_run,
    summarize_unified_judge_rows,
    write_paper_tables,
    write_unified_judge_tables,
)
from src.evaluation.unified_judge import judge_unified_row
from src.explanations.ast_backtranslator import ASTBackTranslationExplainer
from src.explanations.backtranslator import BackTranslator, RStarGenerationError
from src.explanations.code_explainer import CodeExplainer
from src.explanations.direct import DirectExplainer
from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.predicates.ast_extractor import ASTPredicateExtractor
from src.predicates.predicate import Predicate
from src.predicates.distiller import PredicateDistillationError, distill_predicates
from src.predicates.runtime_extractor import extract_execution_predicates
from src.predicates.trace_extractor import TraceExtractor
from src.utils.io import read_yaml, write_json, write_jsonl, write_yaml
from src.utils.logging import setup_logging


DATASETS = {
    "entailmentbank": EntailmentBankDataset,
    "entailmentbank_hard": EntailmentBankDataset,
    "proofwriter": ProofWriterDataset,
    "proofwriter_hard": ProofWriterDataset,
    "prontoqa": PrOntoQADataset,
    "prontoqa_hard": PrOntoQADataset,
    "pfolio": PFolioDataset,
    "pfolio_hard": PFolioDataset,
    "meqa": MEQADataset,
    "multihiertt": MultiHierttDataset,
    "multihiertt_hard": MultiHierttDataset,
    "musique_4hop": MuSiQueDataset,
    "cladder_rung3": CLadderDataset,
    "cladder_rung3_hard": CLadderDataset,
    "math_level34": MathDataset,
    "math_level34_hard": MathDataset,
    "r4c_hard": R4CDataset,
    "2wiki_evidence_hard": TwoWikiDataset,
    "boardgameqa_depth4_hard": BoardgameQADataset,
    "clutrr_8to10_hard": CLUTRRDataset,
    "finqa_hard": FinQADataset,
    "break_drop_hard": BreakDropDataset,
    "hover_4hop_hard": HoVerDataset,
    "feverous_hybrid_hard": FeverousDataset,
}
LOGGER = logging.getLogger(__name__)


def load_config(path: str | Path) -> dict[str, Any]:
    config = read_yaml(path)
    config.setdefault("llm", {})
    config.setdefault("execution", {})
    config.setdefault("predicate_distillation", {})
    config.setdefault("evaluation", {})
    config.setdefault("judge", {})
    return config


def build_components(
    config: dict[str, Any],
    token_saturation_path: Path | None = None,
) -> dict[str, Any]:
    llm_cfg = config.get("llm", {})
    llm = LLMClient(
        model=llm_cfg.get("model"),
        base_url=llm_cfg.get("base_url"),
        api_key=llm_cfg.get("api_key"),
        cache_dir=llm_cfg.get("cache_dir", "outputs/cache"),
        mock=config.get("mock_llm"),
        default_max_tokens=int(llm_cfg.get("max_tokens", 2048)),
        empty_response_retries=int(llm_cfg.get("empty_response_retries", 2)),
        request_timeout_seconds=float(llm_cfg.get("request_timeout_seconds", 180)),
        transport_retries=int(llm_cfg.get("transport_retries", 2)),
        retry_backoff_seconds=float(llm_cfg.get("retry_backoff_seconds", 1.0)),
        reasoning_effort=llm_cfg.get("reasoning_effort"),
        saturation_log_path=token_saturation_path,
    )
    dataset = str(config.get("dataset") or "").lower()
    prompt_path = config.get("prompt_path")
    if not prompt_path:
        dataset_prompt_paths = {
            "pfolio": "configs/prompt_pfo.yaml",
            "pfolio_hard": "configs/prompt_pfo.yaml",
            "boardgameqa_depth4_hard": "configs/prompt_boardgameqa.yaml",
        }
        prompt_path = dataset_prompt_paths.get(dataset, "configs/prompts.yaml")
    prompts = PromptLibrary(prompt_path)
    distillation_cfg = config.get("predicate_distillation", {})
    set_level_cfg = distillation_cfg.get("set_level", {})
    set_level_prompt_path = set_level_cfg.get("prompt_path")
    if (
        str(distillation_cfg.get("strategy", "one_shot")).strip().lower() == "set_level_best_of_k"
        and set_level_prompt_path
    ):
        predicate_prompts = PromptLibrary(prompt_path, overlay_paths=[set_level_prompt_path])
    else:
        predicate_prompts = prompts
    return {
        "llm": llm,
        "prompts": prompts,
        "predicate_prompts": predicate_prompts,
        "code_generator": CodeGenerator(llm, prompts),
        "direct": DirectExplainer(llm, prompts),
        "code_explainer": CodeExplainer(llm, prompts),
        "ast_backtranslator": ASTBackTranslationExplainer(llm, prompts),
        "backtranslator": BackTranslator(llm, prompts),
        "judge": ExplanationJudge(llm, prompts, config.get("judge", {})),
        "gold_coverage_judge": GoldCoverageJudge(llm, prompts, config.get("gold_coverage", {})),
        "gold_importance_annotator": GoldPredicateImportanceAnnotator(llm, prompts, config.get("gold_coverage", {})),
    }


def load_dataset(name: str, limit: int | None = None) -> list:
    datasets_config = read_yaml("configs/datasets.yaml")
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    path = datasets_config.get(name, {}).get("path")
    dataset = DATASETS[name](path) if path else DATASETS[name]()
    loaded_instances = dataset.load()
    instances = []
    seen_ids: set[str] = set()
    for instance in loaded_instances:
        if instance.id in seen_ids:
            continue
        seen_ids.add(instance.id)
        instances.append(instance)
        if limit and len(instances) >= limit:
            break
    for instance in instances:
        if name in {
            "entailmentbank_hard",
            "proofwriter_hard",
            "pfolio_hard",
            "multihiertt_hard",
            "cladder_rung3_hard",
            "math_level34_hard",
            "r4c_hard",
            "2wiki_evidence_hard",
            "boardgameqa_depth4_hard",
            "clutrr_8to10_hard",
            "finqa_hard",
            "break_drop_hard",
            "hover_4hop_hard",
            "feverous_hybrid_hard",
        }:
            instance.dataset = name
        instance.gold_predicates = build_p_gold(instance)
    if not instances:
        expected = f" Expected normalized JSONL at {path}." if path else ""
        raise FileNotFoundError(f"Dataset '{name}' has no instances.{expected}")
    return instances


def _skipped_instance_result(
    instance: Any,
    P_gold: list[dict[str, Any]],
    reason: str,
    error: str,
    code: str = "",
    code_reasoning_spec: dict[str, Any] | None = None,
    execution: ExecutionResult | None = None,
    trace_result: Any = None,
    ast_predicates: list[Predicate] | None = None,
    execution_predicates: list[Predicate] | None = None,
    raw_predicates: list[Predicate] | None = None,
    essential_predicates: list[Predicate] | None = None,
    predicate_distillation_artifacts: dict[str, Any] | None = None,
    R_A: str | None = None,
    R_B: str | None = None,
    R_C: str | None = None,
) -> dict[str, Any]:
    execution = execution or ExecutionResult(False, None, "", "", error, None)
    redact_execution_failure = reason == "code_execution_failed"
    execution_payload = execution.to_dict()
    if redact_execution_failure:
        execution_payload["error"] = None
        execution_payload["stderr"] = None
        execution_payload["trace"] = None
    ast_predicates = ast_predicates or []
    execution_predicates = execution_predicates or []
    raw_predicates = raw_predicates or []
    essential_predicates = essential_predicates or []
    return {
        "id": instance.id,
        "dataset": instance.dataset,
        "question": instance.question,
        "choices": instance.choices,
        "gold_answer": instance.gold_answer,
        "gold_reasoning": instance.gold_reasoning,
        "gold_reference_explanation": None,
        "generated_code": None if redact_execution_failure else code,
        "code_reasoning_spec": code_reasoning_spec,
        "method": {
            "name": "reasoning_back_translation_through_code_derived_predicates",
            "predicate_distillation": f"not_completed_{reason}",
            "R_star_generation": f"not_completed_{reason}",
        },
        "execution": execution_payload,
        "statistics_eligible": False,
        "skip_reason": reason,
        "skip_error": None if redact_execution_failure else error,
        "trace": (
            None
            if redact_execution_failure
            else trace_result.to_dict() if hasattr(trace_result, "to_dict") else trace_result
        ),
        "P_gold": P_gold,
        "ast_predicates": [predicate.to_dict() for predicate in ast_predicates],
        "execution_predicates": [predicate.to_dict() for predicate in execution_predicates],
        "raw_predicates": [predicate.to_dict() for predicate in raw_predicates],
        "essential_predicates": [predicate.to_dict() for predicate in essential_predicates],
        "predicate_distillation_artifacts": predicate_distillation_artifacts,
        "R_A": R_A,
        "R_B": R_B,
        "R_C": R_C,
        "R_star": None,
        "R_star_artifacts": None,
        "predicate_eval": None,
        "explanation_eval": None,
        "gold_coverage": None,
        "explanation_length": None,
        "ablation": None,
    }


def _execution_shape_error(instance: Any, execution: ExecutionResult) -> str | None:
    if execution.answer is None:
        return "Generated code produced an empty answer."
    dataset = str(instance.dataset or "").lower()
    if dataset in {
        "entailmentbank",
        "entailmentbank_hard",
        "musique_4hop",
        "break_drop_hard",
        "hover_4hop_hard",
        "feverous_hybrid_hard",
    } and isinstance(execution.answer, bool):
        return f"{instance.dataset} requires a textual answer, but generated code returned a Boolean."
    return None


def _row_execution_shape_error(row: dict[str, Any]) -> str | None:
    execution = row.get("execution") or {}
    if not execution.get("success"):
        return None
    answer = execution.get("answer")
    if answer is None:
        return "Generated code produced an empty answer."
    dataset = str(row.get("dataset") or "").lower()
    if dataset in {
        "entailmentbank",
        "entailmentbank_hard",
        "musique_4hop",
        "break_drop_hard",
        "hover_4hop_hard",
        "feverous_hybrid_hard",
    } and isinstance(answer, bool):
        return f"{row.get('dataset')} requires a textual answer, but generated code returned a Boolean."
    return None


def run_instance(instance: Any, config: dict[str, Any], components: dict[str, Any] | None = None) -> dict[str, Any]:
    components = components or build_components(config)
    llm = components["llm"]
    if hasattr(llm, "set_request_context"):
        llm.set_request_context(instance_id=str(instance.id), dataset=str(instance.dataset), pipeline_stage="main")
    prompts = components["prompts"]
    llm_cfg = config.get("llm", {})
    execution_cfg = config.get("execution", {})
    timeout = int(execution_cfg.get("timeout_seconds", 3))

    P_gold = instance.gold_predicates
    if not is_canonical_p_gold(P_gold):
        raise ValueError("P_gold must be prepared once during dataset loading before running any pipeline stage.")
    try:
        code = components["code_generator"].generate_code(
            instance.question,
            instance.metadata,
            temperature=float(llm_cfg.get("temperature", 0.0)),
            max_tokens=int(llm_cfg.get("max_tokens", 2048)),
        )
    except Exception as exc:
        return _skipped_instance_result(
            instance,
            P_gold,
            "code_generation_failed",
            str(exc),
            code_reasoning_spec=getattr(components["code_generator"], "last_reasoning_spec", None),
        )
    code_reasoning_spec = getattr(components["code_generator"], "last_reasoning_spec", None)

    execution = execute_code(code, timeout_seconds=timeout)
    repair_retries = max(0, int(execution_cfg.get("code_repair_retries", 0)))
    for repair_attempt in range(repair_retries if not getattr(llm, "mock", False) else 0):
        shape_error = _execution_shape_error(instance, execution) if execution.success else None
        if execution.success and not shape_error:
            break
        repair_error = shape_error or str(execution.error or execution.stderr or "Code execution failed.")
        try:
            code = components["code_generator"].repair_code(
                instance.question,
                code,
                repair_error,
                temperature=float(llm_cfg.get("temperature", 0.0)),
                max_tokens=int(llm_cfg.get("max_tokens", 2048)),
            )
        except Exception as exc:
            LOGGER.warning(
                "Code repair %d/%d failed for id=%s: %s",
                repair_attempt + 1,
                repair_retries,
                instance.id,
                exc,
            )
            break
        execution = execute_code(code, timeout_seconds=timeout)
    if not execution.success:
        return _skipped_instance_result(
            instance, P_gold, "code_execution_failed", str(execution.error or "Code execution failed."),
            code=code, code_reasoning_spec=code_reasoning_spec, execution=execution,
        )
    shape_error = _execution_shape_error(instance, execution)
    if shape_error:
        return _skipped_instance_result(
            instance, P_gold, "code_answer_shape_failed", shape_error,
            code=code, code_reasoning_spec=code_reasoning_spec, execution=execution,
        )

    ast_predicates = []
    execution_predicates = []
    raw_predicates = []
    essential_predicates = []
    predicate_distillation_artifacts: dict[str, Any] = {}
    trace_result = None
    if execution.success:
        ast_predicates = ASTPredicateExtractor().extract(code)
        execution_predicates = extract_execution_predicates(execution.trace, start_index=len(ast_predicates))
        raw_predicates = ast_predicates + execution_predicates
        trace_result = TraceExtractor().extract(code, raw_predicates)
        try:
            distillation_cfg = config.get("predicate_distillation", {})
            essential_predicates = distill_predicates(
                raw_predicates,
                execution,
                code=code,
                question=instance.question,
                llm=llm,
                prompts=components.get("predicate_prompts", prompts),
                max_retries=int(distillation_cfg.get("max_retries", 1)),
                strategy=str(distillation_cfg.get("strategy", "one_shot")),
                strategy_config=distillation_cfg.get("set_level", {}),
                artifacts=predicate_distillation_artifacts,
            )
        except PredicateDistillationError as exc:
            return _skipped_instance_result(
                instance,
                P_gold,
                "predicate_distillation_failed",
                str(exc),
                code=code,
                code_reasoning_spec=code_reasoning_spec,
                execution=execution,
                trace_result=trace_result,
                ast_predicates=ast_predicates,
                execution_predicates=execution_predicates,
                raw_predicates=raw_predicates,
                predicate_distillation_artifacts=predicate_distillation_artifacts or None,
            )

    try:
        R_A = components["direct"].generate(instance.question)
        R_B = components["code_explainer"].generate(instance.question, code)
        R_C = components["ast_backtranslator"].generate(instance.question, code)
    except Exception as exc:
        return _skipped_instance_result(
            instance,
            P_gold,
            "baseline_generation_failed",
            str(exc),
            code=code,
            code_reasoning_spec=code_reasoning_spec,
            execution=execution,
            trace_result=trace_result,
            ast_predicates=ast_predicates,
            execution_predicates=execution_predicates,
            raw_predicates=raw_predicates,
            essential_predicates=essential_predicates,
        )
    try:
        R_star_bundle = components["backtranslator"].generate_bundle(
            instance.question, essential_predicates, R_A, R_B, R_C, runtime_answer=execution.answer
        )
    except RStarGenerationError as exc:
        return _skipped_instance_result(
            instance,
            P_gold,
            "rstar_generation_failed",
            str(exc),
            code=code,
            code_reasoning_spec=code_reasoning_spec,
            execution=execution,
            trace_result=trace_result,
            ast_predicates=ast_predicates,
            execution_predicates=execution_predicates,
            raw_predicates=raw_predicates,
            essential_predicates=essential_predicates,
            R_A=R_A,
            R_B=R_B,
            R_C=R_C,
        )
    R_star = str(R_star_bundle.get("final_explanation", "")).strip()
    gold_reference_explanation = build_dataset_reference_explanation(instance.gold_reasoning, P_gold)
    explanation_length = explanation_length_row(
        gold_reference_explanation,
        {"R_A_direct": R_A, "R_B_code": R_B, "R_C_ast": R_C, "R_star_final": R_star},
    )

    predicate_eval = None
    explanation_eval = None
    gold_coverage = None
    ablation = None
    if not config.get("skip_eval", False):
        if instance.metadata.get("predicate_eval_eligible", True):
            predicate_eval = evaluate_predicate_sets(
                raw_predicates,
                essential_predicates,
                P_gold,
                llm=llm,
                prompts=prompts,
                question=instance.question,
            )
        explanation_eval = components["judge"].evaluate_all(
            instance.question,
            R_A,
            R_B,
            R_C,
            R_star,
            instance.gold_answer,
            instance.gold_reasoning,
        )
        gold_coverage = coverage_row(
            {
                "id": instance.id,
                "dataset": instance.dataset,
                "question": instance.question,
                "P_gold": P_gold,
                "R_A": R_A,
                "R_B": R_B,
                "R_C": R_C,
                "R_star": R_star,
            },
            components["gold_coverage_judge"],
            config.get("gold_coverage", {}),
            components["gold_importance_annotator"],
        )
        gold_coverage["explanation_length"] = explanation_length
    if not config.get("skip_ablation", False):
        ablation = run_ablation(
            components["backtranslator"],
            components["judge"],
            instance.question,
            essential_predicates,
            raw_predicates,
            R_A,
            R_B,
            R_C,
            R_star,
            instance.gold_answer,
            instance.gold_reasoning,
            runtime_answer=execution.answer,
        )

    return {
        "id": instance.id,
        "dataset": instance.dataset,
        "question": instance.question,
        "choices": instance.choices,
        "gold_answer": instance.gold_answer,
        "gold_reasoning": instance.gold_reasoning,
        "gold_reference_explanation": gold_reference_explanation,
        "generated_code": code,
        "code_reasoning_spec": code_reasoning_spec,
        "method": {
            "name": "reasoning_back_translation_through_code_derived_predicates",
            "code_view": "C",
            "trace_view": "tau(C)",
            "raw_predicates": "P_raw",
            "essential_predicates": "P_ess",
            "predicate_distillation": (
                "Best-of-K complete predicate sets are generated from answer-sliced P_raw, scored at set level, refined from the top two, and jointly re-evaluated; mandatory semantic diagnostics define a three-tier final selection gate, all selected predicates retain P_raw provenance, and gold annotations are not provided."
                if predicate_distillation_artifacts
                else "Answer-sliced AST and runtime evidence are merged, then an LLM converts them into a validated semantic P_ess proof graph; gold annotations are not provided."
            ),
            "R_C": "AST-level back-translation from generated code, not predicate verbalization",
            "final_explanation": "R_star",
            "R_star_generation": components["backtranslator"].method_description(),
        },
        "execution": execution.to_dict(),
        "trace": trace_result.to_dict() if trace_result else None,
        "P_gold": P_gold,
        "ast_predicates": [p.to_dict() for p in ast_predicates],
        "statistics_eligible": True,
        "skip_reason": None,
        "execution_predicates": [p.to_dict() for p in execution_predicates],
        "raw_predicates": [p.to_dict() for p in raw_predicates],
        "essential_predicates": [p.to_dict() for p in essential_predicates],
        "predicate_distillation_artifacts": predicate_distillation_artifacts or None,
        "R_A": R_A,
        "R_B": R_B,
        "R_C": R_C,
        "R_star": R_star,
        "R_star_artifacts": R_star_bundle,
        "predicate_eval": predicate_eval,
        "explanation_eval": explanation_eval,
        "gold_coverage": gold_coverage,
        "explanation_length": explanation_length,
        "ablation": ablation,
    }


def run_dataset(config: dict[str, Any]) -> Path:
    dataset_name = config.get("dataset", "entailmentbank")
    limit = config.get("limit")
    target_valid_value = config.get("target_valid")
    target_valid = int(target_valid_value) if target_valid_value is not None else None
    if target_valid is not None and target_valid <= 0:
        raise ValueError("target_valid must be a positive integer.")
    instances = load_dataset(dataset_name, limit=int(limit) if limit else None)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_name = _sanitize_run_name(config.get("run_name") or "") or timestamp
    run_dir = _run_dir(Path(config.get("output_dir", "outputs/runs")), run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    stage = str(config.get("stage", "all"))
    preserve_run_artifacts = stage == "pess_sync"
    if not preserve_run_artifacts:
        if not bool(config.get("resume", False)):
            (run_dir / "run.log").write_text("", encoding="utf-8")
        _add_run_file_logger(run_dir, verbose=bool(config.get("verbose", False)))

    LOGGER.info("Run directory: %s", run_dir)
    LOGGER.info(
        "Dataset: %s; candidate instances: %d; target valid: %s",
        dataset_name,
        len(instances),
        target_valid if target_valid is not None else "all",
    )

    saturation_path = None if preserve_run_artifacts else run_dir / "token_saturation.jsonl"
    components = build_components(config, saturation_path)
    LOGGER.info("Prompt file: %s", components["prompts"].path)
    if stage != "all":
        return _rerun_stage(run_dir, stage, config, components)
    results_path = run_dir / "results.jsonl"
    resume = bool(config.get("resume", False))
    completed = _completed_ids(results_path) if resume else set()
    if not resume:
        _truncate_stage_files(run_dir)
    results = _read_existing_results(results_path) if resume else []
    eligible_count = sum(1 for row in results if is_statistics_eligible(row))
    total = len(instances)
    experiment = str(config.get("experiment", "all"))
    for index, instance in enumerate(instances, start=1):
        if target_valid is not None and eligible_count >= target_valid:
            LOGGER.info(
                "Target reached: %d valid instances after inspecting %d candidates.",
                eligible_count,
                len(results),
            )
            break
        if instance.id in completed:
            LOGGER.info("Progress %d/%d skipped by resume: id=%s", index, total, instance.id)
            continue
        item_start = time.monotonic()
        LOGGER.info("Progress %d/%d started: id=%s", index, total, instance.id)
        try:
            result = run_instance(instance, config, components)
            if experiment == "main":
                result["ablation"] = None
            elif experiment == "ablation":
                result["predicate_eval"] = None
                result["explanation_eval"] = None
                result["gold_coverage"] = None
            _write_stage_rows(run_dir, result, experiment)
        except Exception:
            _write_token_saturation_summary(run_dir)
            LOGGER.exception("Progress %d/%d failed: id=%s", index, total, instance.id)
            raise
        results.append(result)
        if is_statistics_eligible(result):
            eligible_count += 1
        with results_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        elapsed = time.monotonic() - item_start
        LOGGER.info(
            "Progress %d/%d finished: id=%s elapsed=%.1fs execution_success=%s",
            index,
            total,
            instance.id,
            elapsed,
            result.get("execution", {}).get("success"),
        )
    paper_summary = summarize_paper_run(results)
    gold_coverage_rows = [
        row["gold_coverage"]
        for row in results
        if is_statistics_eligible(row) and isinstance(row.get("gold_coverage"), dict)
    ]
    gold_coverage_summary = None
    if gold_coverage_rows:
        gold_coverage_summary = summarize_gold_coverage_rows(gold_coverage_rows, config.get("gold_coverage", {}))
        write_jsonl(run_dir / "gold_coverage.jsonl", gold_coverage_rows)
        write_json(run_dir / "gold_coverage_summary.json", gold_coverage_summary)
        write_gold_coverage_tables(run_dir / "gold_coverage_tables.md", gold_coverage_summary)
    summary = {
        "dataset": dataset_name,
        "num_instances": len(results),
        "num_candidates_inspected": len(results),
        "target_valid_instances": target_valid,
        "target_valid_reached": target_valid is None or eligible_count >= target_valid,
        "num_statistical_instances": paper_summary["num_instances"],
        "num_skipped_statistics": paper_summary["num_instances_skipped"],
        "num_execution_success": sum(1 for row in results if row["execution"]["success"]),
        "predicate_f1_P_ess": (paper_summary["predicates"].get("P_ess") or {}).get("f1"),
        "mean_essential_predicates": (paper_summary["predicates"].get("P_ess") or {}).get("mean_count"),
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "paper_summary.json", paper_summary)
    write_paper_tables(run_dir / "paper_tables.md", paper_summary, gold_coverage_summary)
    _write_token_saturation_summary(run_dir)
    write_yaml(run_dir / "config.yaml", config)
    if target_valid is not None and eligible_count < target_valid:
        raise RuntimeError(
            f"Only {eligible_count} valid instances were produced from {len(results)} inspected candidates; "
            f"target_valid={target_valid}. Results remain in {run_dir}."
        )
    LOGGER.info("Completed run: %s", run_dir)
    return run_dir


def _rerun_stage(run_dir: Path, stage: str, config: dict[str, Any], components: dict[str, Any]) -> Path:
    rows = _read_existing_results(run_dir / "results.jsonl")
    if not rows:
        raise FileNotFoundError(f"Cannot rerun stage '{stage}' without existing results.jsonl in {run_dir}")
    LOGGER.info("Rerun stage: %s; rows: %d", stage, len(rows))
    if stage == "pess_sync":
        return _run_pess_sync_stage(run_dir, rows, config, components)
    if stage == "judge_unified":
        return _run_unified_judge_stage(run_dir, rows, components, config=config)
    if stage == "ablation_coverage":
        return _run_ablation_coverage_stage(run_dir, rows, config, components)
    if stage == "ablation":
        return _run_ablation_pipeline_stage(run_dir, rows, config, components)
    if stage == "gold_coverage":
        return _run_gold_coverage_stage(run_dir, rows, config, components)
    if stage == "gold_prepare":
        (run_dir / "predicate_match.jsonl").write_text("", encoding="utf-8")
        for filename in ("gold_coverage.jsonl", "gold_coverage_summary.json", "gold_coverage_tables.md"):
            (run_dir / filename).unlink(missing_ok=True)
    stage_file = _stage_file_for(stage)
    if stage_file:
        (run_dir / stage_file).write_text("", encoding="utf-8")
    for index, row in enumerate(rows, start=1):
        shape_error = _row_execution_shape_error(row)
        if shape_error:
            row["statistics_eligible"] = False
            row["skip_reason"] = "code_answer_shape_failed"
            row["skip_error"] = shape_error
            LOGGER.info(
                "Stage %s %d/%d skipped: id=%s reason=%s",
                stage, index, len(rows), row.get("id"), row["skip_reason"],
            )
            continue
        recoverable = (
            bool((row.get("execution") or {}).get("success"))
            and (
                stage == "pess"
                or (stage == "rstar" and bool(row.get("essential_predicates")))
            )
        )
        if not is_statistics_eligible(row) and not recoverable:
            row["statistics_eligible"] = False
            row["skip_reason"] = row.get("skip_reason") or "code_execution_failed"
            LOGGER.info("Stage %s %d/%d skipped: id=%s reason=%s", stage, index, len(rows), row.get("id"), row["skip_reason"])
            continue
        LOGGER.info("Stage %s %d/%d started: id=%s", stage, index, len(rows), row.get("id"))
        llm = components.get("llm")
        if hasattr(llm, "set_request_context"):
            llm.set_request_context(
                instance_id=str(row.get("id", "")),
                dataset=str(row.get("dataset", "")),
                pipeline_stage=stage,
            )
        try:
            _apply_stage(row, stage, config, components)
        except (PredicateDistillationError, RStarGenerationError) as exc:
            if stage == "ablation_generate" and isinstance(exc, RStarGenerationError):
                row["ablation"] = None
                row["ablation_skip_reason"] = "ablation_generation_failed"
                row["ablation_skip_error"] = str(exc)
                LOGGER.warning(
                    "Stage %s %d/%d excluded from ablation only: id=%s error=%s",
                    stage, index, len(rows), row.get("id"), exc,
                )
                continue
            row["statistics_eligible"] = False
            row["skip_reason"] = (
                "predicate_distillation_failed" if isinstance(exc, PredicateDistillationError)
                else "rstar_generation_failed"
            )
            row["skip_error"] = str(exc)
            row["R_star"] = None
            row["R_star_artifacts"] = None
            row["predicate_eval"] = None
            row["explanation_eval"] = None
            row["gold_coverage"] = None
            row["ablation"] = None
            LOGGER.warning(
                "Stage %s %d/%d invalid and excluded: id=%s error=%s",
                stage, index, len(rows), row.get("id"), exc,
            )
            continue
        refresh_explanation_length(row)
        if stage_file:
            _write_stage_rows(run_dir, row, "all") if stage == "all" else _write_single_stage_row(run_dir, row, stage)
        LOGGER.info("Stage %s %d/%d finished: id=%s", stage, index, len(rows), row.get("id"))
    write_jsonl(run_dir / "results.jsonl", rows)
    if stage == "gold_prepare" and (run_dir / "main_results.jsonl").exists():
        write_jsonl(run_dir / "main_results.jsonl", rows)
    paper_summary = summarize_paper_run(rows)
    gold_coverage_rows = [
        row["gold_coverage"]
        for row in rows
        if is_statistics_eligible(row) and isinstance(row.get("gold_coverage"), dict)
    ]
    gold_coverage_summary = summarize_gold_coverage_rows(gold_coverage_rows, config.get("gold_coverage", {})) if gold_coverage_rows else None
    write_json(run_dir / "paper_summary.json", paper_summary)
    write_paper_tables(run_dir / "paper_tables.md", paper_summary, gold_coverage_summary)
    write_json(
        run_dir / "summary.json",
        {
            "dataset": rows[0].get("dataset") if rows else config.get("dataset"),
            "num_instances": len(rows),
            "num_statistical_instances": paper_summary["num_instances"],
            "num_skipped_statistics": paper_summary["num_instances_skipped"],
            "num_execution_success": sum(1 for row in rows if row.get("execution", {}).get("success")),
            "predicate_f1_P_ess": (paper_summary["predicates"].get("P_ess") or {}).get("f1"),
            "mean_essential_predicates": (paper_summary["predicates"].get("P_ess") or {}).get("mean_count"),
        },
    )
    _write_token_saturation_summary(run_dir)
    write_yaml(run_dir / "config.yaml", config)
    return run_dir


def _run_pess_sync_stage(
    run_dir: Path,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    components: dict[str, Any],
) -> Path:
    """Regenerate P_ess while preserving every downstream field and artifact."""
    main_results_path = run_dir / "main_results.jsonl"
    main_rows = _read_existing_results(main_results_path)
    if not main_rows:
        raise FileNotFoundError(
            f"Cannot synchronize P_ess without existing main_results.jsonl in {run_dir}"
        )

    eligible = [row for row in rows if is_statistics_eligible(row)]
    if not eligible:
        raise ValueError(f"Cannot synchronize P_ess: no statistically eligible rows in {run_dir}")

    eligible_ids = [str(row.get("id", "")) for row in eligible]
    if any(not row_id for row_id in eligible_ids) or len(set(eligible_ids)) != len(eligible_ids):
        raise ValueError("Cannot synchronize P_ess: eligible result ids must be non-empty and unique.")

    main_ids = {str(row.get("id", "")) for row in main_rows}
    missing_main_ids = [row_id for row_id in eligible_ids if row_id not in main_ids]
    if missing_main_ids:
        preview = ", ".join(missing_main_ids[:5])
        raise ValueError(
            "Cannot synchronize P_ess because main_results.jsonl is missing "
            f"{len(missing_main_ids)} eligible ids, including: {preview}"
        )

    distillation_cfg = config.get("predicate_distillation", {})
    updates: dict[str, dict[str, Any]] = {}
    total = len(eligible)
    for index, row in enumerate(eligible, start=1):
        row_id = str(row["id"])
        LOGGER.info("Stage pess_sync %d/%d started: id=%s", index, total, row_id)
        llm = components.get("llm")
        if hasattr(llm, "set_request_context"):
            llm.set_request_context(
                instance_id=row_id,
                dataset=str(row.get("dataset", "")),
                pipeline_stage="pess_sync",
            )
        artifacts: dict[str, Any] = {}
        distilled = distill_predicates(
            _predicates_from_rows(row.get("raw_predicates") or []),
            _execution_from_row(row),
            code=str(row.get("generated_code", "")),
            question=str(row.get("question", "")),
            llm=components["llm"],
            prompts=components.get("predicate_prompts", components["prompts"]),
            max_retries=int(distillation_cfg.get("max_retries", 1)),
            strategy=str(distillation_cfg.get("strategy", "one_shot")),
            strategy_config=distillation_cfg.get("set_level", {}),
            artifacts=artifacts,
        )
        updates[row_id] = {
            "essential_predicates": [predicate.to_dict() for predicate in distilled],
            "predicate_distillation_artifacts": artifacts or None,
        }
        LOGGER.info("Stage pess_sync %d/%d finished: id=%s", index, total, row_id)

    for row in rows:
        update = updates.get(str(row.get("id", "")))
        if update is not None:
            row.update(update)
    for row in main_rows:
        update = updates.get(str(row.get("id", "")))
        if update is not None:
            row.update(update)

    pess_rows = [
        {
            "id": row["id"],
            "dataset": row["dataset"],
            **updates[str(row["id"])],
        }
        for row in eligible
    ]
    write_jsonl(run_dir / "Pess.jsonl", pess_rows)
    write_jsonl(main_results_path, main_rows)
    write_jsonl(run_dir / "results.jsonl", rows)
    LOGGER.info(
        "Synchronized P_ess for %d eligible rows without invalidating downstream fields: %s",
        len(pess_rows),
        run_dir,
    )
    return run_dir


def _run_unified_judge_stage(
    run_dir: Path,
    main_rows: list[dict[str, Any]],
    components: dict[str, Any],
    allow_missing: bool = False,
    config: dict[str, Any] | None = None,
) -> Path:
    main_rows = [row for row in main_rows if is_statistics_eligible(row)]
    ablation_rows = _load_ablation_generation_rows(run_dir)
    missing = [str(row.get("id")) for row in main_rows if str(row.get("id")) not in ablation_rows]
    if missing:
        preview = ", ".join(missing[:5])
        if not allow_missing:
            raise FileNotFoundError(
                "Unified judge requires ablation_generate.jsonl with explanations for every main row. "
                f"Missing {len(missing)} ids, including: {preview}"
            )
        LOGGER.warning(
            "Unified judge excludes %d rows without complete ablation generation, including: %s",
            len(missing),
            preview,
        )
        main_rows = [row for row in main_rows if str(row.get("id")) in ablation_rows]

    unified_rows = []
    total = len(main_rows)
    for index, row in enumerate(main_rows, start=1):
        LOGGER.info("Stage judge_unified %d/%d started: id=%s", index, total, row.get("id"))
        llm = components.get("llm")
        if hasattr(llm, "set_request_context"):
            llm.set_request_context(
                instance_id=str(row.get("id", "")),
                dataset=str(row.get("dataset", "")),
                pipeline_stage="judge_unified",
            )
        unified_rows.append(judge_unified_row(row, ablation_rows[str(row.get("id"))], components["judge"]))
        LOGGER.info("Stage judge_unified %d/%d finished: id=%s", index, total, row.get("id"))

    summary = summarize_unified_judge_rows(unified_rows, (config or {}).get("judge", {}))
    write_jsonl(run_dir / "unified_judge.jsonl", unified_rows)
    write_json(run_dir / "paper_summary_unified_judge.json", summary)
    write_unified_judge_tables(run_dir / "paper_tables_unified_judge.md", summary)
    _write_token_saturation_summary(run_dir)
    LOGGER.info("Completed unified judge artifacts: %s", run_dir / "unified_judge.jsonl")
    return run_dir

def _run_ablation_coverage_stage(
    run_dir: Path,
    main_rows: list[dict[str, Any]],
    config: dict[str, Any],
    components: dict[str, Any],
) -> Path:
    main_rows = [row for row in main_rows if is_statistics_eligible(row)]
    ablation_rows = _load_ablation_generation_rows(run_dir)
    output_rows = []
    output_path = run_dir / "ablation_coverage.jsonl"
    output_path.write_text("", encoding="utf-8")
    available = [row for row in main_rows if str(row.get("id")) in ablation_rows]
    missing_count = len(main_rows) - len(available)
    if missing_count:
        LOGGER.warning("Ablation coverage excludes %d rows without complete ablation generation.", missing_count)
    total = len(available)
    for index, row in enumerate(available, start=1):
        row_id = str(row.get("id"))
        LOGGER.info("Stage ablation_coverage %d/%d started: id=%s", index, total, row_id)
        llm = components.get("llm")
        if hasattr(llm, "set_request_context"):
            llm.set_request_context(
                instance_id=row_id,
                dataset=str(row.get("dataset", "")),
                pipeline_stage="ablation_coverage",
            )
        evaluated = ablation_coverage_row(
            row,
            ablation_rows[row_id]["ablation"],
            components["gold_coverage_judge"],
            components["gold_importance_annotator"],
        )
        output_rows.append(evaluated)
        _append_jsonl(output_path, evaluated)
        LOGGER.info("Stage ablation_coverage %d/%d finished: id=%s", index, total, row_id)
    summary = summarize_ablation_coverage_rows(output_rows, config.get("gold_coverage", {}))
    write_json(run_dir / "ablation_coverage_summary.json", summary)
    write_ablation_coverage_tables(run_dir / "ablation_coverage_tables.md", summary)
    _write_combined_ablation_artifacts(run_dir)
    _write_token_saturation_summary(run_dir)
    LOGGER.info("Completed ablation coverage artifacts: %s", output_path)
    return run_dir


def _run_ablation_pipeline_stage(
    run_dir: Path,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    components: dict[str, Any],
) -> Path:
    LOGGER.info("Ablation pipeline: generate -> unified judge -> coverage")
    _rerun_stage(run_dir, "ablation_generate", config, components)
    refreshed_rows = _read_existing_results(run_dir / "results.jsonl")
    _run_unified_judge_stage(run_dir, refreshed_rows, components, allow_missing=True, config=config)
    _run_ablation_coverage_stage(run_dir, refreshed_rows, config, components)
    _write_combined_ablation_artifacts(run_dir)
    LOGGER.info("Completed full ablation pipeline: %s", run_dir / "paper_tables_ablation.md")
    return run_dir


def _write_combined_ablation_artifacts(run_dir: Path) -> None:
    judge_table = run_dir / "paper_tables_unified_judge.md"
    coverage_table = run_dir / "ablation_coverage_tables.md"
    if judge_table.exists() and coverage_table.exists():
        judge_text = judge_table.read_text(encoding="utf-8").replace(
            "# Unified Judge Result Tables", "## Unified Judge Result Tables", 1
        )
        coverage_text = coverage_table.read_text(encoding="utf-8").replace(
            "# Ablation Gold Predicate Coverage", "## Ablation Gold Predicate Coverage", 1
        )
        (run_dir / "paper_tables_ablation.md").write_text(
            "# Ablation Experiment Results\n\n" + judge_text + "\n\n" + coverage_text,
            encoding="utf-8",
        )
    judge_summary_path = run_dir / "paper_summary_unified_judge.json"
    coverage_summary_path = run_dir / "ablation_coverage_summary.json"
    if judge_summary_path.exists() and coverage_summary_path.exists():
        write_json(
            run_dir / "ablation_summary.json",
            {
                "unified_judge": json.loads(judge_summary_path.read_text(encoding="utf-8")),
                "gold_coverage": json.loads(coverage_summary_path.read_text(encoding="utf-8")),
            },
        )




def _run_gold_coverage_stage(
    run_dir: Path,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    components: dict[str, Any],
) -> Path:
    """Re-evaluate existing R_A and R_star coverage and persist the new scores."""
    all_rows = rows
    rows = [row for row in rows if is_statistics_eligible(row)]
    output_path = run_dir / "gold_coverage.jsonl"
    resume = bool(config.get("resume", False))
    existing = (
        {
            str(item.get("id")): item
            for item in _read_existing_results(output_path)
            if item.get("evaluation_status") == "ok"
        }
        if resume
        else {}
    )
    if not resume:
        output_path.write_text("", encoding="utf-8")

    output_rows = []
    total = len(rows)
    for index, row in enumerate(rows, start=1):
        row_id = str(row.get("id"))
        if row_id in existing and coverage_has_all_candidates(existing[row_id]):
            reused = existing[row_id]
            if coverage_has_importance_annotation(reused):
                row["gold_coverage"] = reused
                output_rows.append(reused)
                LOGGER.info("Stage gold_coverage %d/%d skipped by resume: id=%s", index, total, row_id)
                continue
            LOGGER.info("Stage gold_coverage %d/%d adding P_gold importance weights: id=%s", index, total, row_id)
            llm = components.get("llm")
            if hasattr(llm, "set_request_context"):
                llm.set_request_context(
                    instance_id=row_id,
                    dataset=str(row.get("dataset", "")),
                    pipeline_stage="gold_predicate_importance",
                )
            reused = attach_importance_to_coverage(
                reused,
                str(row.get("question") or ""),
                row.get("P_gold") or [],
                components["gold_importance_annotator"],
            )
            row["gold_coverage"] = reused
            output_rows.append(reused)
            LOGGER.info("Stage gold_coverage %d/%d updated weighted metrics: id=%s", index, total, row_id)
            continue
        if row_id in existing:
            LOGGER.info("Stage gold_coverage %d/%d rerunning legacy candidate panel: id=%s", index, total, row_id)
        LOGGER.info("Stage gold_coverage %d/%d started: id=%s", index, total, row_id)
        llm = components.get("llm")
        if hasattr(llm, "set_request_context"):
            llm.set_request_context(
                instance_id=row_id,
                dataset=str(row.get("dataset", "")),
                pipeline_stage="gold_coverage",
            )
        evaluated = coverage_row(
            row,
            components["gold_coverage_judge"],
            config.get("gold_coverage", {}),
            components["gold_importance_annotator"],
        )
        row["gold_coverage"] = evaluated
        output_rows.append(evaluated)
        _append_jsonl(output_path, evaluated)
        LOGGER.info("Stage gold_coverage %d/%d finished: id=%s", index, total, row_id)

    for row in rows:
        refresh_explanation_length(row)
        coverage = row.get("gold_coverage")
        if isinstance(coverage, dict):
            coverage["explanation_length"] = row["explanation_length"]
    write_jsonl(output_path, output_rows)
    summary = summarize_gold_coverage_rows(output_rows, config.get("gold_coverage", {}))
    write_json(run_dir / "gold_coverage_summary.json", summary)
    write_gold_coverage_tables(run_dir / "gold_coverage_tables.md", summary)
    write_jsonl(run_dir / "results.jsonl", all_rows)
    if (run_dir / "main_results.jsonl").exists():
        write_jsonl(run_dir / "main_results.jsonl", all_rows)
    paper_summary = summarize_paper_run(all_rows)
    write_json(run_dir / "paper_summary.json", paper_summary)
    write_paper_tables(run_dir / "paper_tables.md", paper_summary, summary)
    _write_token_saturation_summary(run_dir)
    LOGGER.info("Completed gold coverage artifacts: %s", output_path)
    return run_dir


def _load_ablation_generation_rows(run_dir: Path) -> dict[str, dict[str, Any]]:
    for filename in ("ablation_generate.jsonl", "ablation_results.jsonl", "ablation_judge.jsonl"):
        rows = _read_existing_results(run_dir / filename)
        usable = {str(row.get("id")): row for row in rows if isinstance(row.get("ablation"), dict) and row.get("id")}
        if usable:
            return usable
    raise FileNotFoundError(
        "Unified judge requires generated ablation explanations. Run --stage ablation_generate before --stage judge_unified."
    )


def _apply_stage(row: dict[str, Any], stage: str, config: dict[str, Any], components: dict[str, Any]) -> None:
    if stage == "gold_prepare":
        source_predicates = row.get("P_gold") or row.get("gold_predicates_used") or []
        if "P_gold" not in row or not is_canonical_p_gold(source_predicates):
            row["P_gold"] = build_p_gold_from_raw(
                str(row.get("dataset") or ""),
                source_predicates,
                row.get("gold_answer"),
            )
        row.pop("gold_predicates_used", None)
        row["predicate_eval"] = None
        row["gold_coverage"] = None
    elif stage == "pess":
        execution = _execution_from_row(row)
        raw = _predicates_from_rows(row.get("raw_predicates") or [])
        distillation_cfg = config.get("predicate_distillation", {})
        distillation_artifacts: dict[str, Any] = {}
        row["predicate_distillation_artifacts"] = distillation_artifacts
        distilled = distill_predicates(
            raw,
            execution,
            code=str(row.get("generated_code", "")),
            question=str(row.get("question", "")),
            llm=components["llm"],
            prompts=components.get("predicate_prompts", components["prompts"]),
            max_retries=int(distillation_cfg.get("max_retries", 1)),
            strategy=str(distillation_cfg.get("strategy", "one_shot")),
            strategy_config=distillation_cfg.get("set_level", {}),
            artifacts=distillation_artifacts,
        )
        row["essential_predicates"] = [predicate.to_dict() for predicate in distilled]
        row["predicate_distillation_artifacts"] = distillation_artifacts or None
        row["statistics_eligible"] = False
        row["skip_reason"] = "downstream_regeneration_required"
        row["skip_error"] = None
        row["R_star"] = None
        row["R_star_artifacts"] = None
        row["predicate_eval"] = None
        row["explanation_eval"] = None
        row["gold_coverage"] = None
        row["ablation"] = None
    elif stage == "ra":
        row["R_A"] = components["direct"].generate(str(row.get("question", "")))
    elif stage == "rb":
        row["R_B"] = components["code_explainer"].generate(str(row.get("question", "")), str(row.get("generated_code", "")))
    elif stage == "rc":
        row["R_C"] = components["ast_backtranslator"].generate(str(row.get("question", "")), str(row.get("generated_code", "")))
    elif stage == "rstar":
        bundle = components["backtranslator"].generate_bundle(
            str(row.get("question", "")),
            _predicates_from_rows(row.get("essential_predicates") or []),
            str(row.get("R_A", "")),
            str(row.get("R_B", "")),
            str(row.get("R_C", "")),
            runtime_answer=(row.get("execution") or {}).get("answer"),
        )
        row["R_star"] = str(bundle.get("final_explanation", "")).strip()
        row["R_star_artifacts"] = bundle
        row["statistics_eligible"] = True
        row["skip_reason"] = None
        row["skip_error"] = None
        row["predicate_eval"] = None
        row["explanation_eval"] = None
        row["gold_coverage"] = None
        row["ablation"] = None
    elif stage == "predicate_match":
        row["predicate_eval"] = evaluate_predicate_sets(
            _predicates_from_rows(row.get("raw_predicates") or []),
            _predicates_from_rows(row.get("essential_predicates") or []),
            row.get("P_gold") or [],
            llm=components["llm"],
            prompts=components["prompts"],
            question=str(row.get("question", "")),
        )
    elif stage == "judge_rstar":
        explanation_eval = dict(row.get("explanation_eval") or {})
        explanation_eval["R_star_final"] = components["judge"].score_single(
            str(row.get("question", "")),
            str(row.get("R_star", "")),
            label="R_star_final",
            reference_answer=row.get("gold_answer"),
            reference_reasoning=row.get("gold_reasoning"),
        )
        row["explanation_eval"] = explanation_eval
    elif stage == "judge_all":
        row["explanation_eval"] = components["judge"].evaluate_all(
            str(row.get("question", "")),
            str(row.get("R_A", "")),
            str(row.get("R_B", "")),
            str(row.get("R_C", "")),
            str(row.get("R_star", "")),
            row.get("gold_answer"),
            row.get("gold_reasoning"),
        )
    elif stage == "ablation_generate":
        row["ablation"] = generate_ablation_explanations(
            components["backtranslator"],
            str(row.get("question", "")),
            _predicates_from_rows(row.get("essential_predicates") or []),
            _predicates_from_rows(row.get("raw_predicates") or []),
            str(row.get("R_A", "")),
            str(row.get("R_B", "")),
            str(row.get("R_C", "")),
            str(row.get("R_star", "")),
            runtime_answer=(row.get("execution") or {}).get("answer"),
        )
    elif stage == "judge_ablation":
        ablation = row.get("ablation")
        if not isinstance(ablation, dict) or not ablation:
            raise ValueError("Cannot judge ablation before ablation explanations exist; run --stage ablation_generate first.")
        row["ablation"] = judge_ablation_explanations(
            components["judge"],
            str(row.get("question", "")),
            ablation,
            row.get("gold_answer"),
            row.get("gold_reasoning"),
        )
    elif stage == "ablation":
        row["ablation"] = run_ablation(
            components["backtranslator"],
            components["judge"],
            str(row.get("question", "")),
            _predicates_from_rows(row.get("essential_predicates") or []),
            _predicates_from_rows(row.get("raw_predicates") or []),
            str(row.get("R_A", "")),
            str(row.get("R_B", "")),
            str(row.get("R_C", "")),
            str(row.get("R_star", "")),
            row.get("gold_answer"),
            row.get("gold_reasoning"),
            runtime_answer=(row.get("execution") or {}).get("answer"),
        )
    else:
        raise ValueError(f"Unknown stage: {stage}")


def _stage_file_for(stage: str) -> str | None:
    return {
        "pess": "Pess.jsonl",
        "ra": "RA.jsonl",
        "rb": "RB.jsonl",
        "rc": "RC.jsonl",
        "rstar": "RStar.jsonl",
        "predicate_match": "predicate_match.jsonl",
        "judge_rstar": "RStar_judge.jsonl",
        "judge_all": "judge_all.jsonl",
        "ablation_generate": "ablation_generate.jsonl",
        "judge_ablation": "ablation_judge.jsonl",
        "ablation": "ablation_results.jsonl",
        "judge_unified": "unified_judge.jsonl",
        "gold_coverage": "gold_coverage.jsonl",
        "ablation_coverage": "ablation_coverage.jsonl",
    }.get(stage)


def _write_single_stage_row(run_dir: Path, row: dict[str, Any], stage: str) -> None:
    base = {"id": row["id"], "dataset": row["dataset"]}
    if stage == "pess":
        _append_jsonl(
            run_dir / "Pess.jsonl",
            {
                **base,
                "essential_predicates": row.get("essential_predicates", []),
                "predicate_distillation_artifacts": row.get("predicate_distillation_artifacts"),
            },
        )
    elif stage == "ra":
        _append_jsonl(run_dir / "RA.jsonl", {**base, "R_A": row.get("R_A")})
    elif stage == "rb":
        _append_jsonl(run_dir / "RB.jsonl", {**base, "R_B": row.get("R_B")})
    elif stage == "rc":
        _append_jsonl(run_dir / "RC.jsonl", {**base, "R_C": row.get("R_C")})
    elif stage == "rstar":
        _append_jsonl(run_dir / "RStar.jsonl", {**base, "R_star": row.get("R_star"), "R_star_artifacts": row.get("R_star_artifacts")})
    elif stage == "predicate_match":
        _append_jsonl(run_dir / "predicate_match.jsonl", {**base, "predicate_eval": row.get("predicate_eval")})
    elif stage == "judge_rstar":
        _append_jsonl(run_dir / "RStar_judge.jsonl", {**base, "R_star_final": (row.get("explanation_eval") or {}).get("R_star_final")})
    elif stage == "judge_all":
        _append_jsonl(run_dir / "judge_all.jsonl", {**base, "explanation_eval": row.get("explanation_eval")})
    elif stage == "ablation_generate":
        _append_jsonl(run_dir / "ablation_generate.jsonl", {**base, "ablation": row.get("ablation")})
    elif stage == "judge_ablation":
        _append_jsonl(run_dir / "ablation_judge.jsonl", {**base, "ablation": row.get("ablation")})
    elif stage == "ablation":
        _append_jsonl(run_dir / "ablation_results.jsonl", {**base, "ablation": row.get("ablation")})


def _predicates_from_rows(rows: list[dict[str, Any]]) -> list[Predicate]:
    predicates: list[Predicate] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        predicates.append(
            Predicate(
                id=str(row.get("id", "")),
                type=str(row.get("type", "")),
                content=str(row.get("content", "")),
                source=str(row.get("source", "")),
                line_no=row.get("line_no") if isinstance(row.get("line_no"), int) else None,
                variables=list(row.get("variables") or []),
                depends_on=list(row.get("depends_on") or []),
                metadata=dict(row.get("metadata") or {}),
            )
        )
    return predicates


def _execution_from_row(row: dict[str, Any]) -> ExecutionResult:
    execution = row.get("execution") or {}
    return ExecutionResult(
        success=bool(execution.get("success")),
        answer=execution.get("answer"),
        stdout=str(execution.get("stdout", "")),
        stderr=str(execution.get("stderr", "")),
        error=execution.get("error"),
        trace=execution.get("trace"),
    )


def _write_token_saturation_summary(run_dir: Path) -> None:
    events = _read_existing_results(run_dir / "token_saturation.jsonl")
    request_types: dict[str, int] = {}
    stages: dict[str, int] = {}
    truncated_with_content = 0
    instance_ids: set[str] = set()
    for event in events:
        request_type = str(event.get("request_type", "other"))
        request_types[request_type] = request_types.get(request_type, 0) + 1
        stage = str(event.get("pipeline_stage", "unknown"))
        stages[stage] = stages.get(stage, 0) + 1
        if bool(event.get("has_visible_content")):
            truncated_with_content += 1
        instance_id = str(event.get("instance_id", ""))
        if instance_id:
            instance_ids.add(instance_id)
    write_json(
        run_dir / "token_saturation_summary.json",
        {
            "num_saturated_requests": len(events),
            "num_saturated_instances": len(instance_ids),
            "saturated_instance_ids": sorted(instance_ids),
            "num_truncated_with_visible_content": truncated_with_content,
            "by_request_type": request_types,
            "by_pipeline_stage": stages,
        },
    )


STAGE_FILES = (
    "Praw.jsonl",
    "Pess.jsonl",
    "RA.jsonl",
    "RB.jsonl",
    "RC.jsonl",
    "RStar.jsonl",
    "RStar_judge.jsonl",
    "judge_all.jsonl",
    "predicate_match.jsonl",
    "main_results.jsonl",
    "ablation_generate.jsonl",
    "ablation_judge.jsonl",
    "ablation_results.jsonl",
    "unified_judge.jsonl",
    "ablation_coverage.jsonl",
    "results.jsonl",
    "token_saturation.jsonl",
)


def _truncate_stage_files(run_dir: Path) -> None:
    for filename in STAGE_FILES:
        (run_dir / filename).write_text("", encoding="utf-8")
    (run_dir / "token_saturation_summary.json").unlink(missing_ok=True)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _completed_ids(path: Path) -> set[str]:
    return {str(row.get("id")) for row in _read_existing_results(path) if row.get("id")}


def _read_existing_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _write_stage_rows(run_dir: Path, result: dict[str, Any], experiment: str) -> None:
    base = {"id": result["id"], "dataset": result["dataset"]}
    if not is_statistics_eligible(result):
        if experiment in {"all", "main"}:
            _append_jsonl(run_dir / "main_results.jsonl", result)
        return
    _append_jsonl(run_dir / "Praw.jsonl", {**base, "raw_predicates": result.get("raw_predicates", [])})
    _append_jsonl(
        run_dir / "Pess.jsonl",
        {
            **base,
            "essential_predicates": result.get("essential_predicates", []),
            "predicate_distillation_artifacts": result.get("predicate_distillation_artifacts"),
        },
    )
    _append_jsonl(run_dir / "RA.jsonl", {**base, "R_A": result.get("R_A")})
    _append_jsonl(run_dir / "RB.jsonl", {**base, "R_B": result.get("R_B")})
    _append_jsonl(run_dir / "RC.jsonl", {**base, "R_C": result.get("R_C")})
    _append_jsonl(run_dir / "RStar.jsonl", {**base, "R_star": result.get("R_star"), "R_star_artifacts": result.get("R_star_artifacts")})
    if experiment in {"all", "main"}:
        _append_jsonl(run_dir / "predicate_match.jsonl", {**base, "predicate_eval": result.get("predicate_eval")})
        _append_jsonl(run_dir / "judge_all.jsonl", {**base, "explanation_eval": result.get("explanation_eval")})
        _append_jsonl(run_dir / "main_results.jsonl", result)
    if experiment in {"all", "ablation"}:
        _append_jsonl(run_dir / "ablation_results.jsonl", {**base, "ablation": result.get("ablation")})

def _sanitize_run_name(name: Any) -> str:
    value = str(name).strip()
    if not value:
        return ""
    value = re.sub(r'[\\/:*?"<>|]+', "_", value)
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._-")
    if value in {"", ".", ".."}:
        return ""
    return value[:120]


def _run_dir(base_dir: Path, run_name: str) -> Path:
    return base_dir / run_name


def _unique_run_dir(base_dir: Path, run_name: str) -> Path:
    return _run_dir(base_dir, run_name)


def _add_run_file_logger(run_dir: Path, verbose: bool = False) -> None:
    root = logging.getLogger()
    log_path = run_dir / "run.log"
    if any(isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == log_path for handler in root.handlers):
        return
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reasoning Back-Translation through Code-Derived Predicates")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset")
    parser.add_argument("--limit", type=int, help="Maximum number of candidate instances to inspect.")
    parser.add_argument("--target-valid", type=int, help="Stop after this many statistics-eligible instances.")
    parser.add_argument("--output-dir")
    parser.add_argument("--run-name", help="Custom name for this run directory under output_dir.")
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume by skipping ids already in results.jsonl.")
    parser.add_argument("--experiment", choices=["main", "ablation", "all"], default=None)
    parser.add_argument("--stage", choices=["all", "pess", "pess_sync", "ra", "rb", "rc", "rstar", "predicate_match", "judge_rstar", "judge_all", "ablation_generate", "judge_ablation", "judge_unified", "gold_prepare", "gold_coverage", "ablation_coverage", "ablation"], default=None, help="Rerun only one saved stage from an existing run directory.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    for key in ("dataset", "limit", "target_valid", "output_dir", "run_name"):
        value = getattr(args, key.replace("-", "_"), None)
        if value is not None:
            config[key] = value
    if args.mock_llm:
        config["mock_llm"] = True
    if args.skip_eval:
        config["skip_eval"] = True
    if args.skip_ablation:
        config["skip_ablation"] = True
    if args.verbose:
        config["verbose"] = True
    if args.resume:
        config["resume"] = True
    if args.stage:
        config["stage"] = args.stage
    if args.experiment:
        config["experiment"] = args.experiment
        if args.experiment == "main":
            config["skip_ablation"] = True
        elif args.experiment == "ablation":
            config["skip_eval"] = True
            config["skip_ablation"] = False
        elif args.experiment == "all":
            config["skip_eval"] = False
            config["skip_ablation"] = False
    setup_logging(bool(config.get("verbose", False)))
    run_dir = run_dataset(config)
    print(json.dumps({"run_dir": str(run_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

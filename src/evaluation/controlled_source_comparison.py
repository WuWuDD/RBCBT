import json
import random
from pathlib import Path
from statistics import mean
from typing import Any

from src.evaluation.explanation_judge import ExplanationJudge
from src.evaluation.gold_coverage import (
    GoldCoverageJudge,
    attach_importance_annotation_to_coverage,
)
from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.utils.io import read_jsonl, write_json, write_jsonl


CONDITIONS = ("selected", "specification", "no_source", "raw")
SCORE_DIMENSIONS = ("clarity", "completeness", "coherence", "faithfulness", "overall")
COVERAGE_METRICS = ("gold_coverage", "weighted_gold_coverage", "critical_predicate_recall")


class ControlledSourceGenerationError(RuntimeError):
    """A controlled plan or writing response was unusable."""


class ControlledSourceGenerator:
    def __init__(self, llm: LLMClient, prompts: PromptLibrary) -> None:
        self.llm = llm
        self.prompts = prompts

    def generate(
        self,
        question: str,
        runtime_answer: Any,
        source_material: Any,
    ) -> dict[str, Any]:
        serialized_answer = json.dumps(runtime_answer, ensure_ascii=False, default=str)
        serialized_source = json.dumps(source_material, ensure_ascii=False, indent=2, default=str)
        plan_prompt = self.prompts.format(
            "controlled_source_plan",
            question=question,
            runtime_answer=serialized_answer,
            source_material=serialized_source,
        )
        plan_raw = self.llm.generate(plan_prompt).strip()
        plan = _parse_json_object(plan_raw)
        if not isinstance(plan, dict) or not isinstance(plan.get("ordered_steps"), list):
            raise ControlledSourceGenerationError("Planning response did not contain ordered_steps.")

        write_prompt = self.prompts.format(
            "controlled_source_write",
            question=question,
            runtime_answer=serialized_answer,
            reasoning_plan=json.dumps(plan, ensure_ascii=False, indent=2),
        )
        final_raw = self.llm.generate(write_prompt).strip()
        final = _parse_json_object(final_raw)
        explanation = str((final or {}).get("final_explanation") or "").strip()
        if not explanation:
            raise ControlledSourceGenerationError("Writing response did not contain final_explanation.")
        return {"plan": plan, "final": final, "explanation": explanation}


def source_material_for(row: dict[str, Any], condition: str) -> Any:
    if condition == "selected":
        return row.get("essential_predicates") or []
    if condition == "specification":
        specification = row.get("code_reasoning_spec")
        if not isinstance(specification, dict):
            raise ControlledSourceGenerationError("Saved code_reasoning_spec is missing.")
        return specification
    if condition == "no_source":
        return []
    if condition == "raw":
        return row.get("raw_predicates") or []
    raise ValueError(f"Unknown controlled condition: {condition}")


def generate_rows(
    source_rows: list[dict[str, Any]],
    generator: ControlledSourceGenerator,
    conditions: list[str],
    output_path: str | Path,
    resume: bool = False,
) -> list[dict[str, Any]]:
    output_path = Path(output_path)
    previous = {str(row.get("id")): row for row in read_jsonl(output_path)} if resume and output_path.exists() else {}
    generated: list[dict[str, Any]] = []
    for source_row in source_rows:
        row_id = str(source_row.get("id"))
        prior_conditions = (previous.get(row_id) or {}).get("conditions") or {}
        condition_outputs: dict[str, Any] = {}
        for condition in conditions:
            prior = prior_conditions.get(condition)
            if resume and isinstance(prior, dict) and prior.get("status") == "complete":
                condition_outputs[condition] = prior
                continue
            source_material = source_material_for(source_row, condition)
            generator.llm.set_request_context(
                instance_id=row_id,
                pipeline_stage="controlled_source_generate",
                condition=condition,
            )
            try:
                result = generator.generate(
                    str(source_row.get("question") or ""),
                    (source_row.get("execution") or {}).get("answer"),
                    source_material,
                )
                condition_outputs[condition] = {
                    "status": "complete",
                    "source_snapshot": source_material,
                    "source_item_count": _source_item_count(source_material),
                    **result,
                }
            except Exception as exc:
                condition_outputs[condition] = {
                    "status": "failed",
                    "source_snapshot": source_material,
                    "source_item_count": _source_item_count(source_material),
                    "error": f"{type(exc).__name__}: {exc}",
                }
        generated.append(
            {
                "id": row_id,
                "dataset": source_row.get("dataset"),
                "question": source_row.get("question"),
                "gold_answer": source_row.get("gold_answer"),
                "program_answer": (source_row.get("execution") or {}).get("answer"),
                "P_gold": source_row.get("P_gold") or [],
                "conditions": condition_outputs,
                "all_conditions_complete": all(
                    (condition_outputs.get(condition) or {}).get("status") == "complete"
                    for condition in conditions
                ),
            }
        )
        write_jsonl(output_path, generated)
    return generated


def judge_rows(
    generation_rows: list[dict[str, Any]],
    judge: ExplanationJudge,
    conditions: list[str],
    output_path: str | Path,
    resume: bool = False,
) -> list[dict[str, Any]]:
    output_path = Path(output_path)
    previous = {str(row.get("id")): row for row in read_jsonl(output_path)} if resume and output_path.exists() else {}
    outputs: list[dict[str, Any]] = []
    for row in generation_rows:
        row_id = str(row.get("id"))
        if not _has_complete_conditions(row, conditions):
            continue
        if resume and row_id in previous and all(
            condition in (previous[row_id].get("scores") or {}) for condition in conditions
        ):
            outputs.append(previous[row_id])
            continue
        explanations = {
            condition: str(((row.get("conditions") or {}).get(condition) or {}).get("explanation") or "")
            for condition in conditions
        }
        judge.llm.set_request_context(instance_id=row_id, pipeline_stage="controlled_source_judge")
        scores = judge.score_explanations(str(row.get("question") or ""), explanations)
        outputs.append(
            {
                "id": row_id,
                "dataset": row.get("dataset"),
                "scores": scores,
                "conditions": conditions,
            }
        )
        write_jsonl(output_path, outputs)
    return outputs


def coverage_rows(
    generation_rows: list[dict[str, Any]],
    coverage_judge: GoldCoverageJudge,
    conditions: list[str],
    output_path: str | Path,
    importance_by_id: dict[str, dict[str, Any]] | None = None,
    resume: bool = False,
) -> list[dict[str, Any]]:
    output_path = Path(output_path)
    previous = {str(row.get("id")): row for row in read_jsonl(output_path)} if resume and output_path.exists() else {}
    outputs: list[dict[str, Any]] = []
    for row in generation_rows:
        row_id = str(row.get("id"))
        if not _has_complete_conditions(row, conditions):
            continue
        if resume and row_id in previous and all(
            condition in (previous[row_id].get("candidate_coverage") or {}) for condition in conditions
        ):
            outputs.append(previous[row_id])
            continue
        explanations = {
            condition: str(((row.get("conditions") or {}).get(condition) or {}).get("explanation") or "")
            for condition in conditions
        }
        coverage_judge.llm.set_request_context(instance_id=row_id, pipeline_stage="controlled_source_coverage")
        evaluated = coverage_judge.evaluate(
            str(row.get("question") or ""),
            row.get("P_gold") or [],
            explanations,
        )
        annotation = (importance_by_id or {}).get(row_id)
        if isinstance(annotation, dict):
            evaluated = attach_importance_annotation_to_coverage(evaluated, annotation)
        outputs.append(
            {
                "id": row_id,
                "dataset": row.get("dataset"),
                **evaluated,
            }
        )
        write_jsonl(output_path, outputs)
    return outputs


def summarize_controlled_comparison(
    generation_rows: list[dict[str, Any]],
    judge_results: list[dict[str, Any]],
    coverage_results: list[dict[str, Any]],
    conditions: list[str],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = config or {}
    judge_by_id = {str(row.get("id")): row for row in judge_results}
    coverage_by_id = {str(row.get("id")): row for row in coverage_results}
    complete_ids = [str(row.get("id")) for row in generation_rows if _has_complete_conditions(row, conditions)]
    scored_ids = [row_id for row_id in complete_ids if row_id in judge_by_id]
    covered_ids = [row_id for row_id in complete_ids if row_id in coverage_by_id]
    baseline = "selected"
    bootstrap_samples = max(100, int(config.get("bootstrap_samples", 2000)))
    permutation_samples = max(100, int(config.get("permutation_samples", 5000)))
    seed = int(config.get("random_order_seed", 2026))

    score_summary: dict[str, Any] = {}
    score_comparisons: dict[str, Any] = {}
    for condition in conditions:
        score_summary[condition] = {}
        for dimension in SCORE_DIMENSIONS:
            values = [
                _judge_score(judge_by_id[row_id], condition, dimension)
                for row_id in scored_ids
            ]
            numeric = [value for value in values if value is not None]
            score_summary[condition][dimension] = mean(numeric) if numeric else None
        score_summary[condition]["n"] = sum(
            _judge_score(judge_by_id[row_id], condition, "overall") is not None for row_id in scored_ids
        )
        if condition != baseline:
            score_comparisons[condition] = {}
            for dimension in SCORE_DIMENSIONS:
                deltas = []
                for row_id in scored_ids:
                    selected_value = _judge_score(judge_by_id[row_id], baseline, dimension)
                    condition_value = _judge_score(judge_by_id[row_id], condition, dimension)
                    if selected_value is not None and condition_value is not None:
                        deltas.append(selected_value - condition_value)
                score_comparisons[condition][dimension] = _paired_summary(
                    deltas, bootstrap_samples, permutation_samples, seed
                )

    coverage_summary: dict[str, Any] = {}
    coverage_comparisons: dict[str, Any] = {}
    for condition in conditions:
        coverage_summary[condition] = {}
        for metric in COVERAGE_METRICS:
            values = [
                _coverage_score(coverage_by_id[row_id], condition, metric)
                for row_id in covered_ids
            ]
            numeric = [value for value in values if value is not None]
            coverage_summary[condition][metric] = mean(numeric) if numeric else None
        coverage_summary[condition]["n"] = sum(
            _coverage_score(coverage_by_id[row_id], condition, "gold_coverage") is not None
            for row_id in covered_ids
        )
        if condition != baseline:
            coverage_comparisons[condition] = {}
            for metric in COVERAGE_METRICS:
                deltas = []
                for row_id in covered_ids:
                    selected_value = _coverage_score(coverage_by_id[row_id], baseline, metric)
                    condition_value = _coverage_score(coverage_by_id[row_id], condition, metric)
                    if selected_value is not None and condition_value is not None:
                        deltas.append(selected_value - condition_value)
                coverage_comparisons[condition][metric] = _paired_summary(
                    deltas, bootstrap_samples, permutation_samples, seed
                )

    return {
        "conditions": conditions,
        "delta_definition": "selected_minus_condition",
        "generation": {
            "source_rows": len(generation_rows),
            "all_conditions_complete": len(complete_ids),
            "failures_by_condition": {
                condition: sum(
                    ((row.get("conditions") or {}).get(condition) or {}).get("status") != "complete"
                    for row in generation_rows
                )
                for condition in conditions
            },
        },
        "judge": {"means": score_summary, "comparisons": score_comparisons, "n": len(scored_ids)},
        "coverage": {
            "means": coverage_summary,
            "comparisons": coverage_comparisons,
            "n": len(covered_ids),
        },
        "statistics": {
            "bootstrap_samples": bootstrap_samples,
            "permutation_samples": permutation_samples,
            "seed": seed,
        },
    }


def render_controlled_tables(summary: dict[str, Any]) -> str:
    conditions = summary.get("conditions") or []
    lines = [
        "# Controlled Source Comparison",
        "",
        "All conditions use the same task, program answer, model, decoding settings, and two-call plan-to-write procedure. Only the planning source changes.",
        "",
        "## Explanation Quality",
        "",
        "| condition | clarity | completeness | coherence | faithfulness | overall | n |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    judge_means = (summary.get("judge") or {}).get("means") or {}
    for condition in conditions:
        item = judge_means.get(condition) or {}
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} |".format(
                condition,
                _fmt(item.get("clarity")),
                _fmt(item.get("completeness")),
                _fmt(item.get("coherence")),
                _fmt(item.get("faithfulness")),
                _fmt(item.get("overall")),
                item.get("n", 0),
            )
        )
    lines.extend(
        [
            "",
            "## Selected Minus Baseline",
            "",
            "| baseline | metric | delta | 95% CI | paired p | Selected W/T/L | n |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for baseline, metrics in ((summary.get("judge") or {}).get("comparisons") or {}).items():
        for metric in SCORE_DIMENSIONS:
            comparison = metrics.get(metric) or {}
            ci = comparison.get("bootstrap_95_ci") or [None, None]
            lines.append(
                "| {} | {} | {} | [{}, {}] | {} | {}/{}/{} | {} |".format(
                    baseline,
                    metric,
                    _fmt_signed(comparison.get("mean_delta")),
                    _fmt(ci[0]),
                    _fmt(ci[1]),
                    _fmt(comparison.get("paired_randomization_p")),
                    comparison.get("wins", 0),
                    comparison.get("ties", 0),
                    comparison.get("losses", 0),
                    comparison.get("n", 0),
                )
            )
    lines.extend(
        [
            "",
            "## Gold-Predicate Coverage",
            "",
            "| condition | raw coverage | weighted coverage | critical recall | n |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    coverage_means = (summary.get("coverage") or {}).get("means") or {}
    for condition in conditions:
        item = coverage_means.get(condition) or {}
        lines.append(
            "| {} | {} | {} | {} | {} |".format(
                condition,
                _fmt(item.get("gold_coverage")),
                _fmt(item.get("weighted_gold_coverage")),
                _fmt(item.get("critical_predicate_recall")),
                item.get("n", 0),
            )
        )
    lines.append("")
    return "\n".join(lines)


def write_controlled_outputs(path: str | Path, summary: dict[str, Any]) -> None:
    path = Path(path)
    write_json(path / "summary.json", summary)
    (path / "tables.md").write_text(render_controlled_tables(summary), encoding="utf-8")


def load_importance_annotations(source_run: str | Path) -> dict[str, dict[str, Any]]:
    path = Path(source_run) / "gold_coverage.jsonl"
    if not path.exists():
        return {}
    return {
        str(row.get("id")): row.get("P_gold_importance")
        for row in read_jsonl(path)
        if isinstance(row.get("P_gold_importance"), dict)
    }


def _has_complete_conditions(row: dict[str, Any], conditions: list[str]) -> bool:
    items = row.get("conditions") or {}
    return all((items.get(condition) or {}).get("status") == "complete" for condition in conditions)


def _source_item_count(source_material: Any) -> int:
    if isinstance(source_material, list):
        return len(source_material)
    if isinstance(source_material, dict) and isinstance(source_material.get("ordered_steps"), list):
        return len(source_material["ordered_steps"])
    return 0


def _parse_json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _judge_score(row: dict[str, Any], condition: str, dimension: str) -> float | None:
    value = ((((row.get("scores") or {}).get(condition) or {}).get("scores") or {}).get(dimension))
    return float(value) if isinstance(value, (int, float)) else None


def _coverage_score(row: dict[str, Any], condition: str, metric: str) -> float | None:
    item = ((row.get("candidate_coverage") or {}).get(condition) or {})
    if not bool(item.get("evaluation_valid", True)):
        return None
    value = item.get(metric)
    return float(value) if isinstance(value, (int, float)) else None


def _paired_summary(
    deltas: list[float],
    bootstrap_samples: int,
    permutation_samples: int,
    seed: int,
) -> dict[str, Any]:
    if not deltas:
        return {
            "mean_delta": None,
            "bootstrap_95_ci": [None, None],
            "paired_randomization_p": None,
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "n": 0,
        }
    rng = random.Random(seed)
    observed = mean(deltas)
    bootstrap = sorted(
        mean(rng.choice(deltas) for _ in deltas)
        for _ in range(bootstrap_samples)
    )
    lower = bootstrap[int(0.025 * (len(bootstrap) - 1))]
    upper = bootstrap[int(0.975 * (len(bootstrap) - 1))]
    extreme = 0
    for _ in range(permutation_samples):
        permuted = mean(value if rng.random() < 0.5 else -value for value in deltas)
        if abs(permuted) >= abs(observed):
            extreme += 1
    tolerance = 1e-12
    return {
        "mean_delta": observed,
        "bootstrap_95_ci": [lower, upper],
        "paired_randomization_p": (extreme + 1) / (permutation_samples + 1),
        "wins": sum(value > tolerance for value in deltas),
        "ties": sum(abs(value) <= tolerance for value in deltas),
        "losses": sum(value < -tolerance for value in deltas),
        "n": len(deltas),
    }


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def _fmt_signed(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):+.3f}"

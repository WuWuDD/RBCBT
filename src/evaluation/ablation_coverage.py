from pathlib import Path
from statistics import mean
from typing import Any

from src.datasets.gold_predicates import is_canonical_p_gold, p_gold_source
from src.evaluation.gold_coverage import (
    GoldCoverageJudge,
    GoldPredicateImportanceAnnotator,
    _paired_comparison,
    attach_importance_annotation_to_coverage,
    attach_importance_to_coverage,
)
from src.evaluation.unified_judge import ABLATION_LABELS


def ablation_coverage_row(
    main_row: dict[str, Any],
    ablation: dict[str, Any],
    judge: GoldCoverageJudge,
    importance_annotator: GoldPredicateImportanceAnnotator | None,
) -> dict[str, Any]:
    predicates = main_row.get("P_gold") or []
    if not is_canonical_p_gold(predicates):
        raise ValueError("Ablation coverage requires persisted canonical P_gold.")
    explanations = {}
    for label in ABLATION_LABELS:
        item = ablation.get(label)
        if not isinstance(item, dict) or item.get("explanation") is None:
            raise ValueError(f"Missing ablation explanation: {label}")
        explanations[label] = str(item["explanation"])
    evaluated = judge.evaluate(str(main_row.get("question") or ""), predicates, explanations)
    result = {
        "id": main_row.get("id"),
        "dataset": main_row.get("dataset"),
        "p_gold_source": p_gold_source(predicates),
        **evaluated,
    }
    annotation = (main_row.get("gold_coverage") or {}).get("P_gold_importance")
    if isinstance(annotation, dict):
        return attach_importance_annotation_to_coverage(result, annotation)
    return attach_importance_to_coverage(
        result,
        str(main_row.get("question") or ""),
        predicates,
        importance_annotator,
    )


def summarize_ablation_coverage_rows(
    rows: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = config or {}
    summaries = {}
    for label in ABLATION_LABELS:
        items = [((row.get("candidate_coverage") or {}).get(label) or {}) for row in rows]
        valid = [
            item
            for item in items
            if bool(item.get("evaluation_valid", True)) and int(item.get("gold_predicate_count", 0)) > 0
        ]
        summaries[label] = {
            "mean_gold_coverage": _mean_numeric(valid, "gold_coverage"),
            "mean_weighted_gold_coverage": _mean_numeric(valid, "weighted_gold_coverage"),
            "mean_critical_predicate_recall": _mean_numeric(valid, "critical_predicate_recall"),
            "mean_word_count": _mean_numeric(valid, "word_count"),
            "num_evaluated": len(valid),
            "num_weighted_evaluated": len(
                [item for item in valid if isinstance(item.get("weighted_gold_coverage"), (int, float))]
            ),
            "num_invalid": len(items) - len(valid),
        }
    comparisons = {
        metric: {
            label: _comparison(rows, metric, label, config)
            for label in ABLATION_LABELS
            if label != "Rstar_complete"
        }
        for metric in ("gold_coverage", "weighted_gold_coverage", "critical_predicate_recall")
    }
    return {
        "num_rows": len(rows),
        "candidate_summaries": summaries,
        "comparison_reference": "Rstar_complete",
        "comparisons": comparisons,
    }


def render_ablation_coverage_tables(summary: dict[str, Any]) -> str:
    candidates = summary.get("candidate_summaries") or {}
    lines = [
        "# Ablation Gold Predicate Coverage",
        "",
        "All ablation explanations are anonymously matched against the same dataset-side P_gold. Persisted blinded importance weights are reused from the main experiment.",
        "",
        "| ablation condition | raw coverage | weighted coverage | critical recall | mean words | raw n | weighted n | invalid n |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ABLATION_LABELS:
        item = candidates.get(label) or {}
        lines.append(
            f"| {label} | {_fmt(item.get('mean_gold_coverage'))} | "
            f"{_fmt(item.get('mean_weighted_gold_coverage'))} | "
            f"{_fmt(item.get('mean_critical_predicate_recall'))} | "
            f"{_fmt(item.get('mean_word_count'))} | {item.get('num_evaluated', 0)} | "
            f"{item.get('num_weighted_evaluated', 0)} | {item.get('num_invalid', 0)} |"
        )
    lines.extend(
        [
            "",
            "| metric | comparison | mean delta | bootstrap 95% CI | paired randomization p | n |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    metric_names = {
        "gold_coverage": "raw coverage",
        "weighted_gold_coverage": "weighted coverage",
        "critical_predicate_recall": "critical predicate recall",
    }
    for metric, label in metric_names.items():
        for condition in ABLATION_LABELS:
            if condition == "Rstar_complete":
                continue
            comparison = ((summary.get("comparisons") or {}).get(metric) or {}).get(condition) or {}
            ci = comparison.get("bootstrap_95_ci") or [None, None]
            lines.append(
                f"| {label} | Rstar_complete - {condition} | {_fmt(comparison.get('mean_delta'))} | "
                f"[{_fmt(ci[0])}, {_fmt(ci[1])}] | {_fmt(comparison.get('paired_randomization_p'))} | "
                f"{comparison.get('n', 0)} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_ablation_coverage_tables(path: str | Path, summary: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_ablation_coverage_tables(summary), encoding="utf-8")


def _comparison(
    rows: list[dict[str, Any]],
    metric: str,
    condition: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    paired = []
    for row in rows:
        candidates = row.get("candidate_coverage") or {}
        complete = candidates.get("Rstar_complete") or {}
        ablated = candidates.get(condition) or {}
        if (
            bool(complete.get("evaluation_valid", True))
            and bool(ablated.get("evaluation_valid", True))
            and isinstance(complete.get(metric), (int, float))
            and isinstance(ablated.get(metric), (int, float))
        ):
            paired.append(float(complete[metric]) - float(ablated[metric]))
    return _paired_comparison(
        paired,
        bootstrap_samples=int(config.get("bootstrap_samples", 2000)),
        permutation_samples=int(config.get("permutation_samples", 5000)),
        seed=int(config.get("random_order_seed", 2026)),
    )


def _mean_numeric(items: list[dict[str, Any]], key: str) -> float | None:
    values = [float(item[key]) for item in items if isinstance(item.get(key), (int, float))]
    return mean(values) if values else None


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"

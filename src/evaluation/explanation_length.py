import re
from statistics import mean, median
from typing import Any


EXPLANATION_FIELDS = {
    "R_A_direct": "R_A",
    "R_B_code": "R_B",
    "R_C_ast": "R_C",
    "R_star_final": "R_star",
}


def build_dataset_reference_explanation(
    gold_reasoning: list[Any] | None,
    gold_predicates: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Build a full dataset-side reference rationale without using gold_answer."""
    steps = [str(step).strip() for step in (gold_reasoning or []) if str(step).strip()]
    if steps:
        text = "\n".join(steps)
        return _reference(text, "dataset_gold_reasoning")

    # Historical result files did not persist gold_reasoning. Their canonical
    # P_gold still comes from the dataset annotation, never a model output.
    predicate_text = [
        str(predicate.get("content") or "").strip()
        for predicate in (gold_predicates or [])
        if isinstance(predicate, dict) and str(predicate.get("content") or "").strip()
    ]
    if predicate_text:
        return _reference("\n".join(predicate_text), "persisted_canonical_P_gold_fallback")
    return None


def explanation_length_row(
    reference: dict[str, Any] | None,
    explanations: dict[str, str],
) -> dict[str, Any]:
    reference_words = int((reference or {}).get("word_count") or 0)
    candidates = {}
    for label, explanation in explanations.items():
        text = str(explanation or "").strip()
        words = word_count(text)
        candidates[label] = {
            "word_count": words,
            "character_count": len(text),
            "word_delta_vs_reference": words - reference_words if reference_words else None,
            "word_ratio_to_reference": words / reference_words if reference_words else None,
        }
    return {
        "dataset_reference": reference,
        "candidate_lengths": candidates,
    }


def refresh_explanation_length(row: dict[str, Any]) -> None:
    reference = build_dataset_reference_explanation(
        row.get("gold_reasoning") or [],
        row.get("P_gold") or [],
    )
    row["gold_reference_explanation"] = reference
    row["explanation_length"] = explanation_length_row(
        reference,
        {label: str(row.get(field) or "") for label, field in EXPLANATION_FIELDS.items()},
    )


def summarize_explanation_lengths(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = sorted({label for row in rows for label in ((row.get("explanation_length") or {}).get("candidate_lengths") or {})})
    source_counts: dict[str, int] = {}
    for row in rows:
        reference = ((row.get("explanation_length") or {}).get("dataset_reference") or {})
        source = reference.get("source") if isinstance(reference, dict) else None
        if source:
            source_counts[str(source)] = source_counts.get(str(source), 0) + 1

    candidates = {}
    for label in labels:
        items = [
            ((row.get("explanation_length") or {}).get("candidate_lengths") or {}).get(label)
            for row in rows
        ]
        valid = [item for item in items if isinstance(item, dict) and isinstance(item.get("word_ratio_to_reference"), (int, float))]
        candidates[label] = {
            "mean_word_count": _mean(valid, "word_count"),
            "median_word_count": _median(valid, "word_count"),
            "mean_reference_word_count": _mean_reference(rows, label),
            "mean_word_ratio_to_reference": _mean(valid, "word_ratio_to_reference"),
            "median_word_ratio_to_reference": _median(valid, "word_ratio_to_reference"),
            "mean_word_delta_vs_reference": _mean(valid, "word_delta_vs_reference"),
            "num_evaluated": len(valid),
        }
    return {
        "num_rows": len(rows),
        "num_rows_with_dataset_reference": sum(source_counts.values()),
        "reference_sources": source_counts,
        "candidate_summaries": candidates,
    }


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", str(text or "")))


def _reference(text: str, source: str) -> dict[str, Any]:
    return {
        "text": text,
        "source": source,
        "word_count": word_count(text),
        "character_count": len(text),
    }


def _mean(items: list[dict[str, Any]], key: str) -> float | None:
    values = [float(item[key]) for item in items if isinstance(item.get(key), (int, float))]
    return mean(values) if values else None


def _median(items: list[dict[str, Any]], key: str) -> float | None:
    values = [float(item[key]) for item in items if isinstance(item.get(key), (int, float))]
    return median(values) if values else None


def _mean_reference(rows: list[dict[str, Any]], label: str) -> float | None:
    values = []
    for row in rows:
        candidate = ((row.get("explanation_length") or {}).get("candidate_lengths") or {}).get(label) or {}
        reference = ((row.get("explanation_length") or {}).get("dataset_reference") or {})
        if isinstance(candidate.get("word_ratio_to_reference"), (int, float)) and isinstance(reference.get("word_count"), int):
            values.append(float(reference["word_count"]))
    return mean(values) if values else None

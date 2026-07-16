from pathlib import Path
from statistics import mean
from typing import Any


SCORE_DIMS = ("clarity", "completeness", "coherence", "faithfulness", "overall")
PREDICATE_SETS = ("P_raw", "P_ess")
PREDICATE_COUNT_KEYS = {
    "P_raw": "raw_predicates",
    "P_ess": "essential_predicates",
}


def summarize_paper_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "num_instances": len(rows),
        "predicates": _predicate_summary(rows),
        "explanations": _explanation_summary(rows),
        "ablation": _ablation_summary(rows),
    }


def render_paper_tables(
    summary: dict[str, Any],
    gold_coverage_summary: dict[str, Any] | None = None,
) -> str:
    lines = [
        "# Result Tables",
        "",
        "Judge scores are independent 0-100 rubric scores for each explanation; overall is computed as the arithmetic mean of clarity, completeness, coherence, and faithfulness.",
        "",
        "## Predicate Quality",
        "",
    ]
    predicate_rows = [_predicate_row_values(name, summary["predicates"].get(name, {})) for name in PREDICATE_SETS]
    lines.extend(
        _markdown_table(
            ["predicate set", "precision", "recall", "F1", "mean count", "count / P_raw", "n"],
            predicate_rows,
            numeric_columns={1, 2, 3, 4, 5, 6},
        )
    )
    lines.extend(["", "## Explanation Judge Scores (100-point)", ""])
    explanation_rows = [_score_row_values(name, stats) for name, stats in summary["explanations"].items()]
    lines.extend(
        _markdown_table(
            ["explanation", "clarity", "completeness", "coherence", "faithfulness", "overall", "n"],
            explanation_rows,
            numeric_columns={1, 2, 3, 4, 5, 6},
        )
    )
    lines.extend(["", "## Ablation Judge Scores (100-point)", ""])
    ablation_rows = [_score_row_values(name, stats) for name, stats in summary["ablation"].items()]
    lines.extend(
        _markdown_table(
            ["ablation condition", "clarity", "completeness", "coherence", "faithfulness", "overall", "n"],
            ablation_rows,
            numeric_columns={1, 2, 3, 4, 5, 6},
        )
    )
    if gold_coverage_summary:
        coverage = gold_coverage_summary.get("candidate_summaries") or {}
        comparison = ((gold_coverage_summary.get("comparison") or {}).get("R_star_final_minus_R_A_direct") or {})
        ci = comparison.get("bootstrap_95_ci") or [None, None]
        coverage_rows = []
        for label in ("R_A_direct", "R_star_final"):
            item = coverage.get(label) or {}
            coverage_rows.append([
                label,
                _fmt(item.get("mean_gold_coverage")),
                _fmt(item.get("mean_coverage_per_100_words")),
                _fmt(item.get("mean_word_count")),
                item.get("num_evaluated", 0),
                item.get("num_invalid", 0),
            ])
        lines.extend(["", "## Gold Predicate Coverage", ""])
        lines.extend(
            _markdown_table(
                ["explanation", "coverage", "coverage / 100 words", "mean words", "valid n", "invalid n"],
                coverage_rows,
                numeric_columns={1, 2, 3, 4, 5},
            )
        )
        lines.extend([
            "",
            "| comparison | mean delta | bootstrap 95% CI | paired randomization p | n |",
            "|---|---:|---:|---:|---:|",
            "| R_star_final - R_A_direct | {} | [{}, {}] | {} | {} |".format(
                _fmt(comparison.get("mean_delta")),
                _fmt(ci[0]),
                _fmt(ci[1]),
                _fmt(comparison.get("paired_randomization_p")),
                comparison.get("n", 0),
            ),
        ])
    lines.append("")
    return "\n".join(lines)


def write_paper_tables(
    path: str | Path,
    summary: dict[str, Any],
    gold_coverage_summary: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_paper_tables(summary, gold_coverage_summary), encoding="utf-8")


def summarize_unified_judge_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize independent main and ablation views from one canonical judge panel."""
    main_labels = sorted({label for row in rows for label in (row.get("main_explanation_eval") or {}).keys()})
    ablation_labels = sorted({label for row in rows for label in (row.get("ablation_explanation_eval") or {}).keys()})
    return {
        "num_instances": len(rows),
        "main": {
            label: _score_summary([(row.get("main_explanation_eval") or {}).get(label) for row in rows])
            for label in main_labels
        },
        "ablation": {
            label: _score_summary([(row.get("ablation_explanation_eval") or {}).get(label) for row in rows])
            for label in ablation_labels
        },
    }


def render_unified_judge_tables(summary: dict[str, Any]) -> str:
    lines = [
        "# Unified Judge Result Tables",
        "",
        "All main and ablation explanations for each instance are anonymously scored in the same randomized judge panel. Rstar_complete reuses the exact canonical score of R_star_final.",
        "",
        "## Main Experiment Judge Scores (100-point)",
        "",
    ]
    main_rows = [_score_row_values(name, stats) for name, stats in summary.get("main", {}).items()]
    lines.extend(
        _markdown_table(
            ["explanation", "clarity", "completeness", "coherence", "faithfulness", "overall", "n"],
            main_rows,
            numeric_columns={1, 2, 3, 4, 5, 6},
        )
    )
    lines.extend(["", "## Ablation Judge Scores (100-point)", ""])
    ablation_rows = [_score_row_values(name, stats) for name, stats in summary.get("ablation", {}).items()]
    lines.extend(
        _markdown_table(
            ["ablation condition", "clarity", "completeness", "coherence", "faithfulness", "overall", "n"],
            ablation_rows,
            numeric_columns={1, 2, 3, 4, 5, 6},
        )
    )
    lines.append("")
    return "\n".join(lines)


def write_unified_judge_tables(path: str | Path, summary: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_unified_judge_tables(summary), encoding="utf-8")


def _predicate_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw_counts = [len(row.get("raw_predicates") or []) for row in rows]
    mean_raw = mean(raw_counts) if raw_counts else 0.0
    return {name: _predicate_set_summary(rows, name, mean_raw) for name in PREDICATE_SETS}


def _predicate_set_summary(rows: list[dict[str, Any]], name: str, mean_raw: float) -> dict[str, Any]:
    evals = []
    for row in rows:
        predicate_eval = row.get("predicate_eval") or {}
        if name in predicate_eval:
            evals.append(predicate_eval.get(name) or {})
        elif name == "P_ess" and "precision" in predicate_eval:
            # Backward compatibility for older run files.
            evals.append(predicate_eval)
        else:
            evals.append({})
    count_key = PREDICATE_COUNT_KEYS[name]
    counts = [len(row.get(count_key) or []) for row in rows]
    mean_count = mean(counts) if counts else 0.0
    return {
        "precision": _mean_present(evals, "precision"),
        "recall": _mean_present(evals, "recall"),
        "f1": _mean_present(evals, "f1"),
        "mean_count": mean_count,
        "count_ratio_to_P_raw": mean_count / mean_raw if mean_raw else 0.0,
        "num_evaluated": sum(
            1
            for item in evals
            if any(isinstance(item.get(metric), (int, float)) for metric in ("precision", "recall", "f1"))
        ),
    }


def _explanation_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = sorted({label for row in rows for label in (row.get("explanation_eval") or {}).keys()})
    return {label: _score_summary([(row.get("explanation_eval") or {}).get(label) for row in rows]) for label in labels}


def _ablation_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = sorted({label for row in rows for label in (row.get("ablation") or {}).keys()})
    return {
        label: _score_summary([((row.get("ablation") or {}).get(label) or {}).get("score") for row in rows])
        for label in labels
    }


def _score_summary(items: list[dict[str, Any] | None]) -> dict[str, Any]:
    present = [item for item in items if isinstance(item, dict)]
    mean_scores = {dim: _mean_values([_score(item, dim) for item in present]) for dim in SCORE_DIMS if dim != "overall"}
    base_dims = ["clarity", "completeness", "coherence", "faithfulness"]
    base_values = [mean_scores.get(dim) for dim in base_dims]
    mean_scores["overall"] = mean([float(value) for value in base_values if isinstance(value, (int, float))]) if all(isinstance(value, (int, float)) for value in base_values) else None
    return {
        "mean_scores": mean_scores,
        "num_scored": len(present),
        "judge_scale": "0-100",
    }


def _score(item: dict[str, Any], dim: str) -> Any:
    scores = item.get("scores", {})
    return scores.get(dim) if isinstance(scores, dict) else None


def _mean_present(items: list[dict[str, Any]], key: str) -> float | None:
    return _mean_values([item.get(key) for item in items])


def _mean_values(values: list[Any]) -> float | None:
    numeric = [float(value) for value in values if isinstance(value, (int, float))]
    return mean(numeric) if numeric else None


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def _predicate_row_values(name: str, stats: dict[str, Any]) -> list[Any]:
    return [
        name,
        _fmt(stats.get("precision")),
        _fmt(stats.get("recall")),
        _fmt(stats.get("f1")),
        _fmt(stats.get("mean_count")),
        _fmt(stats.get("count_ratio_to_P_raw")),
        stats.get("num_evaluated", 0),
    ]


def _score_row_values(name: str, stats: dict[str, Any]) -> list[Any]:
    scores = stats.get("mean_scores", {})
    return [
        name,
        _fmt(scores.get("clarity")),
        _fmt(scores.get("completeness")),
        _fmt(scores.get("coherence")),
        _fmt(scores.get("faithfulness")),
        _fmt(scores.get("overall")),
        stats.get("num_scored", 0),
    ]


def _markdown_table(headers: list[str], rows: list[list[Any]], numeric_columns: set[int]) -> list[str]:
    string_rows = [[str(value) for value in row] for row in rows]
    all_rows = [headers] + string_rows
    widths = [max(len(row[index]) for row in all_rows) for index in range(len(headers))]

    def format_row(row: list[str]) -> str:
        cells = []
        for index, value in enumerate(row):
            cells.append(value.rjust(widths[index]) if index in numeric_columns else value.ljust(widths[index]))
        return "| " + " | ".join(cells) + " |"

    separator_cells = []
    for index, width in enumerate(widths):
        if index in numeric_columns:
            separator_cells.append("-" * max(3, width - 1) + ":")
        else:
            separator_cells.append("-" * max(3, width))

    return [format_row(headers), "| " + " | ".join(separator_cells) + " |", *[format_row(row) for row in string_rows]]

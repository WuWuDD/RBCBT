import random
from pathlib import Path
from statistics import mean
from typing import Any

from src.evaluation.eligibility import eligible_rows
from src.evaluation.explanation_length import summarize_explanation_lengths


SCORE_DIMS = ("clarity", "completeness", "coherence", "faithfulness", "overall")
PREDICATE_SETS = ("P_raw", "P_ess")
PREDICATE_COUNT_KEYS = {
    "P_raw": "raw_predicates",
    "P_ess": "essential_predicates",
}


def summarize_paper_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    rows = eligible_rows(rows)
    return {
        "num_instances": len(rows),
        "num_instances_total": total,
        "num_instances_skipped": total - len(rows),
        "predicates": _predicate_summary(rows),
        "explanations": _explanation_summary(rows),
        "ablation": _ablation_summary(rows),
        "explanation_lengths": summarize_explanation_lengths(rows),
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
    length_summary = summary.get("explanation_lengths") or {}
    length_rows = []
    for label in ("R_A_direct", "R_B_code", "R_C_ast", "R_star_final"):
        item = (length_summary.get("candidate_summaries") or {}).get(label) or {}
        length_rows.append([
            label,
            _fmt(item.get("mean_word_count")),
            _fmt(item.get("median_word_count")),
            _fmt(item.get("mean_reference_word_count")),
            _fmt(item.get("mean_word_ratio_to_reference")),
            _fmt(item.get("median_word_ratio_to_reference")),
            _fmt(item.get("mean_word_delta_vs_reference")),
            item.get("num_evaluated", 0),
        ])
    lines.extend(["", "## Explanation Length vs. Dataset Reference Rationale", ""])
    lines.append("The reference is the complete dataset-provided gold rationale/proof (`gold_reasoning`), never the short answer label. Legacy rows without that field are explicitly marked as a persisted canonical P_gold fallback.")
    lines.append("")
    lines.extend(
        _markdown_table(
            ["explanation", "mean words", "median words", "mean reference words", "mean length ratio", "median length ratio", "mean word delta", "n"],
            length_rows,
            numeric_columns={1, 2, 3, 4, 5, 6, 7},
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
        comparison_groups = (
            ("raw coverage", gold_coverage_summary.get("comparison") or {}),
            ("weighted coverage", gold_coverage_summary.get("weighted_comparison") or {}),
            ("critical predicate recall", gold_coverage_summary.get("critical_comparison") or {}),
        )
        coverage_rows = []
        for label in ("R_A_direct", "R_B_code", "R_C_ast", "R_star_final"):
            item = coverage.get(label) or {}
            coverage_rows.append([
                label,
                _fmt(item.get("mean_gold_coverage")),
                _fmt(item.get("mean_weighted_gold_coverage")),
                _fmt(item.get("mean_critical_predicate_recall")),
                _fmt(item.get("mean_coverage_per_100_words")),
                _fmt(item.get("mean_weighted_coverage_per_100_words")),
                _fmt(item.get("mean_word_count")),
                item.get("num_evaluated", 0),
                item.get("num_weighted_evaluated", 0),
                item.get("num_invalid", 0),
            ])
        lines.extend(["", "## Gold Predicate Coverage", ""])
        lines.extend(
            _markdown_table(
                ["explanation", "raw coverage", "weighted coverage", "critical recall", "raw / 100 words", "weighted / 100 words", "mean words", "raw n", "weighted n", "invalid n"],
                coverage_rows,
                numeric_columns={1, 2, 3, 4, 5, 6, 7, 8, 9},
            )
        )
        lines.extend([
            "",
            "| metric | comparison | mean delta | bootstrap 95% CI | paired randomization p | n |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for metric, comparisons in comparison_groups:
            for baseline in ("R_A_direct", "R_B_code", "R_C_ast"):
                comparison = comparisons.get(f"R_star_final_minus_{baseline}", {})
                ci = comparison.get("bootstrap_95_ci") or [None, None]
                lines.append(
                    "| {} | R_star_final - {} | {} | [{}, {}] | {} | {} |".format(
                        metric,
                        baseline,
                        _fmt(comparison.get("mean_delta")),
                        _fmt(ci[0]),
                        _fmt(ci[1]),
                        _fmt(comparison.get("paired_randomization_p")),
                        comparison.get("n", 0),
                    )
                )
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


def summarize_unified_judge_rows(
    rows: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize independent main and ablation views from one canonical judge panel."""
    config = config or {}
    rows = eligible_rows(rows)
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
        "ablation_comparisons": _unified_ablation_comparisons(rows, ablation_labels, config),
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
    comparisons = (summary.get("ablation_comparisons") or {}).get("conditions", {})
    ablation_rows = []
    for name, stats in summary.get("ablation", {}).items():
        row = _score_row_values(name, stats)
        comparison = comparisons.get(name)
        if comparison:
            ci = comparison.get("bootstrap_95_ci") or [None, None]
            row.extend(
                [
                    _fmt_signed(comparison.get("mean_delta")),
                    f"[{_fmt(ci[0])}, {_fmt(ci[1])}]",
                    "{}/{}/{}".format(
                        comparison.get("full_wins", 0),
                        comparison.get("ties", 0),
                        comparison.get("full_losses", 0),
                    ),
                ]
            )
        else:
            row.extend(["--", "--", "--"])
        ablation_rows.append(row)
    lines.extend(
        _markdown_table(
            [
                "ablation condition",
                "clarity",
                "completeness",
                "coherence",
                "faithfulness",
                "overall",
                "n",
                "delta vs Full",
                "paired bootstrap 95% CI",
                "Full W/T/L",
            ],
            ablation_rows,
            numeric_columns={1, 2, 3, 4, 5, 6},
        )
    )
    lines.extend(
        [
            "",
            "Delta is condition minus Full (Rstar_complete). Full W/T/L counts instances where Full scores higher than, ties, or scores lower than the condition.",
        ]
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


def _unified_ablation_comparisons(
    rows: list[dict[str, Any]],
    labels: list[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    baseline = "Rstar_complete"
    bootstrap_samples = max(100, int(config.get("bootstrap_samples", 2000)))
    seed = int(config.get("random_order_seed", 2026))
    conditions: dict[str, Any] = {}
    for label in labels:
        if label == baseline:
            continue
        deltas = []
        for row in rows:
            evaluations = row.get("ablation_explanation_eval") or {}
            full = _item_overall(evaluations.get(baseline))
            condition = _item_overall(evaluations.get(label))
            if full is not None and condition is not None:
                deltas.append(condition - full)
        conditions[label] = _paired_delta_summary(
            deltas,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
    return {
        "baseline": baseline,
        "delta_definition": "condition_minus_full",
        "wtl_definition": "full_higher_tie_lower",
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
        "conditions": conditions,
    }


def _item_overall(item: Any) -> float | None:
    if not isinstance(item, dict):
        return None
    scores = item.get("scores")
    if not isinstance(scores, dict):
        return None
    values = [scores.get(dim) for dim in ("clarity", "completeness", "coherence", "faithfulness")]
    if not all(isinstance(value, (int, float)) for value in values):
        return None
    return mean(float(value) for value in values)


def _paired_delta_summary(values: list[float], bootstrap_samples: int, seed: int) -> dict[str, Any]:
    if not values:
        return {
            "mean_delta": None,
            "bootstrap_95_ci": [None, None],
            "full_wins": 0,
            "ties": 0,
            "full_losses": 0,
            "n": 0,
        }
    rng = random.Random(seed)
    bootstrap = [
        mean(rng.choice(values) for _ in values)
        for _ in range(bootstrap_samples)
    ]
    bootstrap.sort()
    lower = bootstrap[int(0.025 * (len(bootstrap) - 1))]
    upper = bootstrap[int(0.975 * (len(bootstrap) - 1))]
    tolerance = 1e-12
    return {
        "mean_delta": mean(values),
        "bootstrap_95_ci": [lower, upper],
        "full_wins": sum(value < -tolerance for value in values),
        "ties": sum(abs(value) <= tolerance for value in values),
        "full_losses": sum(value > tolerance for value in values),
        "n": len(values),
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


def _fmt_signed(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):+.3f}"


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

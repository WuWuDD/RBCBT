"""Explanation-quality tables with aligned source columns and paired statistics."""

from __future__ import annotations

import csv
from itertools import combinations
from statistics import mean

from experiments import review_utils as shared
from experiments.selection_ablation.core import DISPLAY, METHODS


COMPARISON_NAMES = {"full_minus_one_pass": "R* - One-pass",
                    "full_minus_without_refinement": "R* - Without refinement",
                    "one_pass_minus_without_refinement": "One-pass - Without refinement"}


def average(values):
    return mean(values) if values else None


def table(headers, rows):
    """Pad Markdown source and right-align numeric columns, including n/a."""
    rows = [list(map(str, row)) for row in rows]
    cells = [list(map(str, headers)), *rows]
    if any(len(row) != len(headers) for row in cells):
        raise ValueError("Table row does not match its headers")
    widths = [max(3, *(len(row[column]) for row in cells)) for column in range(len(headers))]
    def render(row):
        return "| " + " | ".join(value.ljust(width) if column == 0 else value.rjust(width)
                                  for column, (value, width) in enumerate(zip(row, widths))) + " |"
    separator = ["-" * widths[0], *("-" * (width - 1) + ":" for width in widths[1:])]
    return "\n".join([render(cells[0]), render(separator), *(render(row) for row in rows)])


def summarize(settings, source, selections, folder):
    from experiments.selection_ablation.run import complete_panel, generation_records, index
    generated = generation_records(folder)
    judged = index(folder / "joint_judge.jsonl")
    ids = [row["id"] for row in source]
    complete_ids = [i for i in ids if complete_panel(i, generated) is not None]
    quality_ids = [i for i in complete_ids if judged.get(i, {}).get("status") == "complete"]
    summary = {"requested_n": len(ids), "source_ids": ids, "three_arm_generation_ids": complete_ids,
        "quality_ids": quality_ids,
        "protocol": {"quality_scale": "0-100; overall is the external arithmetic mean",
                     "comparison_direction": "first method minus second method",
                     "statistics": settings["statistics"],
                     "confidence_intervals": "paired percentile bootstrap, instance resampling",
                     "p_values": "two-sided paired sign-flip randomization, plus-one correction; unadjusted",
                     "eligibility": "frozen source IDs, no answer-correctness or score threshold; no fallback scores"},
        "methods": {}, "comparisons": {}, "generation_issues": [], "evaluation_issues": []}
    quality_rows = []
    for method in METHODS:
        scores = {dim: average([judged[i]["scores"][method][dim] for i in quality_ids])
                  for dim in (*shared.DIMS, "overall")}
        summary["methods"][method] = {"quality_n": len(quality_ids), "scores": scores,
            "generation_complete_n": sum(generated[method].get(i, {}).get("status") == "complete" for i in ids),
            "same_candidate_as_full_n": sum(selections[i][method]["candidate_id"] == selections[i]["full"]["candidate_id"] for i in ids)}
        quality_rows.append([DISPLAY[method], len(quality_ids),
                             *[shared.number(scores[d]) for d in (*shared.DIMS, "overall")]])
    for first, second in combinations(METHODS, 2):
        label = f"{first}_minus_{second}"
        summary["comparisons"][label] = {metric: shared.paired([
            judged[i]["scores"][first][metric] - judged[i]["scores"][second][metric] for i in quality_ids],
            settings["statistics"]) for metric in (*shared.DIMS, "overall")}
    per_instance = []
    for row_id in ids:
        for method in METHODS:
            state = generated[method].get(row_id, {})
            if state.get("status") != "complete":
                summary["generation_issues"].append({"id": row_id, "method": method,
                    "status": state.get("status", "not_started"), "error": state.get("error")})
            per_instance.append({"id": row_id, "method": method,
                "candidate_id": selections[row_id][method]["candidate_id"],
                "predicate_count": selections[row_id][method]["predicate_count"],
                "generation_status": state.get("status", "not_started"),
                "quality_included": row_id in quality_ids,
                "scores": judged[row_id]["scores"][method] if row_id in quality_ids else None})
        state = judged.get(row_id, {})
        if state.get("status") != "complete":
            summary["evaluation_issues"].append({"id": row_id, "stage": "judge",
                "status": state.get("status", "not_started"), "error": state.get("error")})
    shared.save(folder / "summary.json", summary)
    shared.save_rows(folder / "per_instance.jsonl", per_instance)
    with (folder / "per_instance.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["id", "method", "candidate_id", "predicate_count", "generation_status", "quality_included",
                  *shared.DIMS, "overall"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in per_instance:
            writer.writerow({**{field: item.get(field) for field in fields[:6]}, **(item["scores"] or {})})
    comparisons = []
    for label, results in summary["comparisons"].items():
        item = results["overall"]
        comparisons.append([COMPARISON_NAMES[label], item["n"], shared.number(item["mean_delta"]),
            "[" + ", ".join(shared.number(v) for v in item["ci95"]) + "]", shared.number(item["p"], 5),
            "/".join(str(item[key]) for key in ("wins", "ties", "losses"))])
    with (folder / "paired_comparisons.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["comparison", "metric", "n", "mean_delta", "ci_low", "ci_high", "p", "wins", "ties", "losses"])
        writer.writeheader()
        for comparison, results in summary["comparisons"].items():
            for metric, result in results.items():
                writer.writerow({"comparison": comparison, "metric": metric,
                    **{key: result[key] for key in ("n", "mean_delta", "p", "wins", "ties", "losses")},
                    "ci_low": result["ci95"][0], "ci_high": result["ci95"][1]})
    headers = ["Method", "N", *[dim.title() for dim in shared.DIMS], "Overall"]
    comparison_headers = ["Comparison", "N", "Delta Overall", "95% CI", "Paired p", "W/T/L"]
    text = "\n\n".join([
        "# Explanation Quality",
        f"Requested: {len(ids)}; all three generated: {len(complete_ids)}; jointly judged: {len(quality_ids)}.",
        table(headers, quality_rows),
        "## Paired Overall Comparisons", table(comparison_headers, comparisons),
        "Scores are on a 0-100 scale; Overall is the arithmetic mean of the four dimensions. All rows use the same paired instances.",
        "Delta is the first method minus the second; W/T/L reports the first method's wins/ties/losses.",
        "95% CI: paired bootstrap; p: two-sided paired sign-flip test (unadjusted). Parameters and all dimension-level comparisons are saved in summary.json and paired_comparisons.csv.",
        "Upstream candidate artifacts are frozen. All three explanations use the same fresh plan/write procedure; historical R* scores are not copied.",
    ]) + "\n"
    (folder / "results_table.md").write_text(text, encoding="utf-8")
    with (folder / "results_table.tex").open("w", encoding="utf-8") as handle:
        for title, labels, values in (("Explanation quality", headers, quality_rows),
                                      ("Paired Overall comparisons", comparison_headers, comparisons)):
            handle.write("% " + title + "\n\\begin{tabular}{l" + "r" * (len(labels) - 1) + "}\n")
            for cells in [labels, *values]:
                handle.write(" & ".join(shared.latex(v) for v in cells) + " \\\\\n")
            handle.write("\\end{tabular}\n\n")
    return text

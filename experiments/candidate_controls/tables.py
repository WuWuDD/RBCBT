"""Aligned tables for the four candidate-control explanations."""

import math
from typing import Any


def _number(value: Any, decimals: int = 2) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    return f"{value:,.{decimals}f}"


def render_result_table(summary: dict[str, Any]) -> str:
    headers = ["Method", "N", "Clarity", "Completeness", "Coherence", "Faithfulness",
               "Overall", "Words", "Total tokens", "API tokens"]
    rows = []
    for method, label in summary["method_labels"]:
        scores = summary.get("scores", {}).get(method, {})
        usage = summary.get("generation_usage", {}).get(method, {})
        rows.append([label, str(summary.get("jointly_judged_n", 0)),
                     *[_number(scores.get(key)) for key in
                       ("clarity", "completeness", "coherence", "faithfulness", "overall")],
                     _number(scores.get("mean_words"), 1),
                     _number(usage.get("total_tokens_mean_paired"), 0),
                     _number(usage.get("actual_api_tokens_mean_paired"), 0)])
    widths = [max(4, max(len(row[index]) for row in [headers, *rows])) for index in range(len(headers))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(value.ljust(widths[index]) if index == 0 else value.rjust(widths[index])
                                   for index, value in enumerate(row)) + " |"

    separator = "| " + " | ".join("-" * width if index == 0 else "-" * (width - 1) + ":"
                                    for index, width in enumerate(widths)) + " |"
    output = [f"Planned: {summary.get('source_planned', 0)}; jointly judged: {summary.get('jointly_judged_n', 0)}.",
              f"Completed: length-matched {summary.get('refine_complete', 0)}; "
              f"unconstrained {summary.get('unmatched_complete', 0)}; direct {summary.get('direct_complete', 0)}.",
              "", line(headers), separator, *[line(row) for row in rows], "",
              "All means use the same jointly judged instances. Scores: 0-100; Words: mean output word count.",
              "Total tokens = API tokens + local-cache equivalent tokens, per instance; API tokens count real requests only.",
              "Cache-equivalent tokens are not newly consumed compute. Replayed rounds are not independent model calls.",
              "Frozen R* generation usage is unavailable (n/a). Each final arm's full-path cost includes its shared prefix."]
    activity = summary.get("refinement_activity")
    if activity:
        output.append(f"Revision activity (paired instances): mean completed rounds {_number(activity.get('mean_completed_rounds'), 1)}, "
                      f"no-issue rounds {_number(activity.get('mean_no_issue_rounds'), 1)}, "
                      f"unchanged rounds {_number(activity.get('mean_unchanged_rounds'), 1)}.")
        usage = summary.get("generation_usage", {}).get("Candidate_length_matched", {})
        output.append(f"Length-targeted path: mean API responses {_number(usage.get('api_responses_mean_paired'), 1)}, "
                      f"cache hits {_number(usage.get('cache_hits_mean_paired'), 1)}.")
    budget = summary.get("budget_match", {})
    if budget:
        gap = budget.get("relative_gap")
        gap_text = f"{gap:+.1%}" if isinstance(gap, (int, float)) else "n/a"
        output.append(f"Combined generation budget (shared prefix counted once, judge excluded): "
                      f"target {_number(budget.get('target_combined_tokens'), 0)}, "
                      f"measured {_number(budget.get('measured_combined_tokens_mean'), 0)} tokens per instance; gap {gap_text}.")
        output.append(f"Cost-only estimated refinement rounds: {budget.get('suggested_refine_rounds')}; "
                      f"within configured tolerance: {budget.get('within_tolerance')}.")
        if budget.get("target_combined_tokens") is None:
            output.append("No measured comparable budget supplied; token matching is unverified.")
    return "\n".join(output) + "\n"

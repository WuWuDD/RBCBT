from src.evaluation.explanation_length import (
    build_dataset_reference_explanation,
    explanation_length_row,
    refresh_explanation_length,
    summarize_explanation_lengths,
)
from src.evaluation.paper_metrics import render_paper_tables, summarize_paper_run


def test_complete_gold_reasoning_is_used_instead_of_short_answer_label() -> None:
    reference = build_dataset_reference_explanation(
        ["Fact A supports intermediate B.", "Intermediate B entails the final conclusion."],
        [{"content": "answer(yes)"}],
    )
    assert reference is not None
    assert reference["source"] == "dataset_gold_reasoning"
    assert reference["text"] == "Fact A supports intermediate B.\nIntermediate B entails the final conclusion."
    assert "yes" not in reference["text"]


def test_length_summary_reports_ratios_to_dataset_rationale() -> None:
    row = {
        "gold_reasoning": ["one two three four"],
        "P_gold": [{"content": "answer(short)"}],
        "R_A": "one two",
        "R_B": "one two three four",
        "R_C": "one two three four five six",
        "R_star": "one two three",
    }
    refresh_explanation_length(row)
    summary = summarize_explanation_lengths([row])
    assert summary["num_rows_with_dataset_reference"] == 1
    assert summary["candidate_summaries"]["R_A_direct"]["mean_word_ratio_to_reference"] == 0.5
    assert summary["candidate_summaries"]["R_B_code"]["mean_word_ratio_to_reference"] == 1.0
    assert summary["candidate_summaries"]["R_C_ast"]["mean_word_ratio_to_reference"] == 1.5

    paper_summary = summarize_paper_run([row])
    table = render_paper_tables(paper_summary)
    assert "Explanation Length vs. Dataset Reference Rationale" in table
    assert "mean length ratio" in table


def test_historical_p_gold_fallback_never_uses_gold_answer() -> None:
    row = explanation_length_row(
        build_dataset_reference_explanation([], [{"content": "first proof predicate"}, {"content": "second proof predicate"}]),
        {"R_star_final": "a generated explanation"},
    )
    assert row["dataset_reference"]["source"] == "persisted_canonical_P_gold_fallback"
    assert row["candidate_lengths"]["R_star_final"]["word_ratio_to_reference"] == 3 / 6

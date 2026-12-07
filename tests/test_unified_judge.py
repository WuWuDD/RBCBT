from src.evaluation.unified_judge import judge_unified_row
from src.evaluation.paper_metrics import render_unified_judge_tables, summarize_unified_judge_rows


class FakeJudge:
    def score_explanations(self, question, explanations, reference_answer="", reference_reasoning=""):
        assert len(explanations) == 10
        assert reference_answer == "gold"
        assert reference_reasoning == ["gold step"]
        return {
            label: {
                "label": label,
                "scores": {"clarity": 90.0, "completeness": 91.0, "coherence": 92.0, "faithfulness": 93.0, "overall": 91.5},
                "judge_scale": "0-100",
            }
            for label in explanations
        }


def test_unified_judge_reuses_canonical_rstar_score() -> None:
    main = {
        "id": "x", "dataset": "unit", "question": "Task", "gold_answer": "gold",
        "gold_reasoning": ["gold step"],
        "R_A": "ra", "R_B": "rb", "R_C": "rc", "R_star": "rstar",
    }
    ablation = {
        "id": "x",
        "ablation": {
            "Rstar_complete": {"explanation": "rstar"},
            "minus_P_ess": {"explanation": "a"},
            "minus_R_A": {"explanation": "b"},
            "minus_R_B": {"explanation": "c"},
            "minus_R_C": {"explanation": "d"},
            "P_ess_only": {"explanation": "e"},
            "P_raw_instead_of_P_ess": {"explanation": "f"},
        },
    }
    row = judge_unified_row(main, ablation, FakeJudge())
    assert row["candidate_count"] == 10
    assert row["main_explanation_eval"]["R_star_final"]["scores"] == row["ablation_explanation_eval"]["Rstar_complete"]["scores"]
    assert row["ablation_explanation_eval"]["Rstar_complete"]["label"] == "Rstar_complete"


def test_unified_summary_reports_paired_ablation_statistics() -> None:
    def scored(label: str, overall: float) -> dict:
        return {
            "label": label,
            "scores": {
                "clarity": overall,
                "completeness": overall,
                "coherence": overall,
                "faithfulness": overall,
                "overall": overall,
            },
        }

    rows = [
        {
            "execution": {"success": True},
            "statistics_eligible": True,
            "main_explanation_eval": {"R_star_final": scored("R_star_final", 90)},
            "ablation_explanation_eval": {
                "Rstar_complete": scored("Rstar_complete", 90),
                "minus_R_B": scored("minus_R_B", score),
            },
        }
        for score in (88, 92, 90)
    ]
    summary = summarize_unified_judge_rows(rows, {"bootstrap_samples": 100, "random_order_seed": 7})
    comparison = summary["ablation_comparisons"]["conditions"]["minus_R_B"]
    assert comparison["mean_delta"] == 0
    assert comparison["full_wins"] == 1
    assert comparison["ties"] == 1
    assert comparison["full_losses"] == 1
    assert comparison["n"] == 3
    table = render_unified_judge_tables(summary)
    assert "delta vs Full" in table
    assert "Full W/T/L" in table
    assert "1/1/1" in table

from src.evaluation.unified_judge import judge_unified_row


class FakeJudge:
    def score_explanations(self, question, explanations):
        assert len(explanations) == 9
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
        "id": "x", "dataset": "unit", "question": "Task",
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
        },
    }
    row = judge_unified_row(main, ablation, FakeJudge())
    assert row["candidate_count"] == 9
    assert row["main_explanation_eval"]["R_star_final"]["scores"] == row["ablation_explanation_eval"]["Rstar_complete"]["scores"]
    assert row["ablation_explanation_eval"]["Rstar_complete"]["label"] == "Rstar_complete"

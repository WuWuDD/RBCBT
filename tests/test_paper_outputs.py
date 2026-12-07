from src.codegen.executor import execute_code
from src.datasets.base import DatasetInstance
from src.datasets.gold_predicates import effective_gold_predicates
from src.evaluation.paper_metrics import render_paper_tables, summarize_paper_run
from src.predicates.runtime_extractor import extract_execution_predicates


def test_execution_trace_and_runtime_answer_predicate() -> None:
    result = execute_code("x = 2\ny = 3\nanswer = x + y\n")
    assert result.success
    assert result.trace
    assert result.trace[-1]["event"] == "final_state"
    assert result.trace[-1]["variables"]["answer"] == 5
    predicates = extract_execution_predicates(result.trace, start_index=3)
    contents = [predicate.content for predicate in predicates]
    assert "runtime_value(x, 2)" in contents
    assert "runtime_value(y, 3)" in contents
    assert "answer_value(5)" in contents


def test_gold_reasoning_fallback_predicates() -> None:
    instance = DatasetInstance(
        id="x",
        dataset="unit",
        question="q",
        gold_answer="yes",
        gold_reasoning=["A implies B.", "A is true."],
    )
    predicates = effective_gold_predicates(instance)
    assert len(predicates) == 1
    assert predicates[-1]["content"] == "answer(yes)"


def test_paper_summary_tables() -> None:
    rows = [
        {
            "execution": {"success": True},
            "predicate_eval": {
                "P_raw": {"precision": 0.4, "recall": 0.75, "f1": 0.522},
                "P_ess": {"precision": 0.5, "recall": 1.0, "f1": 0.666},
            },
            "ast_predicates": [{}, {}, {}],
            "execution_predicates": [{}],
            "raw_predicates": [{}, {}, {}, {}],
            "essential_predicates": [{}, {}],
            "explanation_eval": {
                "R_A_direct": {
                    "label": "R_A_direct",
                    "scores": {
                        "clarity": 80,
                        "completeness": 76,
                        "coherence": 78,
                        "faithfulness": 74,
                        "overall": 76,
                    },
                    "judge_scale": "0-100",
                },
                "R_star_final": {
                    "label": "R_star_final",
                    "scores": {
                        "clarity": 86,
                        "completeness": 88,
                        "coherence": 84,
                        "faithfulness": 90,
                        "overall": 88,
                    },
                    "judge_scale": "0-100",
                },
            },
            "ablation": {},
        }
    ]
    summary = summarize_paper_run(rows)
    table = render_paper_tables(summary)
    rstar_scores = summary["explanations"]["R_star_final"]["mean_scores"]
    expected_overall = (
        rstar_scores["clarity"]
        + rstar_scores["completeness"]
        + rstar_scores["coherence"]
        + rstar_scores["faithfulness"]
    ) / 4
    assert rstar_scores["overall"] == expected_overall
    assert summary["predicates"]["P_ess"]["f1"] == 0.666
    assert summary["predicates"]["P_ess"]["mean_count"] == 2
    assert "## Predicate Quality" in table
    assert "| P_ast |" not in table
    assert "| P_exec |" not in table
    assert "P_raw" in table
    assert "P_ess" in table
    assert "Explanation Judge Scores (100-point)" in table
    assert "R_star_final" in table


def test_paper_summary_excludes_execution_failures() -> None:
    successful = {
        "execution": {"success": True},
        "raw_predicates": [{}, {}],
        "essential_predicates": [{}],
        "predicate_eval": {"P_ess": {"precision": 0.5, "recall": 0.5, "f1": 0.5}},
        "explanation_eval": {"R_star_final": {"scores": {"clarity": 80, "completeness": 80, "coherence": 80, "faithfulness": 80}}},
    }
    failed = {
        "execution": {"success": False},
        "statistics_eligible": False,
        "raw_predicates": [{}, {}, {}, {}],
        "essential_predicates": [{}, {}, {}],
        "predicate_eval": {"P_ess": {"precision": 1.0, "recall": 1.0, "f1": 1.0}},
        "explanation_eval": {"R_star_final": {"scores": {"clarity": 100, "completeness": 100, "coherence": 100, "faithfulness": 100}}},
    }
    summary = summarize_paper_run([successful, failed])
    assert summary["num_instances"] == 1
    assert summary["num_instances_total"] == 2
    assert summary["num_instances_skipped"] == 1
    assert summary["predicates"]["P_ess"]["mean_count"] == 1
    assert summary["explanations"]["R_star_final"]["mean_scores"]["overall"] == 80

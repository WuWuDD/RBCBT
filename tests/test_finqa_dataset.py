from statistics import mean

from src.datasets.finqa_builder import (
    evaluate_finqa_program,
    finqa_gold_predicates,
    parse_finqa_program,
)
from src.datasets.formatting import format_finqa_question
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def _synthetic_finqa_row() -> dict:
    return {
        "pre_text": ["Public report sentence."],
        "post_text": ["Another public sentence."],
        "table": [["metric", "2022", "2023"], ["revenue", "10", "15"]],
        "qa": {
            "question": "What is the final computed value?",
            "answer": "6",
            "exe_ans": 6,
            "program": "add(10, 5), subtract(#0, 3), multiply(#1, 2), divide(#2, 4)",
            "steps": [
                {"op": "add1-1", "arg1": "10", "arg2": "5", "res": "15"},
                {"op": "minus1-2", "arg1": "#0", "arg2": "3", "res": "12"},
                {"op": "multiply1-3", "arg1": "#1", "arg2": "2", "res": "24"},
                {"op": "divide1-4", "arg1": "#2", "arg2": "4", "res": "6"},
            ],
            "gold_inds": {
                "text_0": "Public report sentence.",
                "table_1": "revenue in 2022 is 10 and revenue in 2023 is 15.",
            },
        },
    }


def test_finqa_program_and_gold_predicates_are_mechanical() -> None:
    row = _synthetic_finqa_row()
    steps = parse_finqa_program(row["qa"]["program"])
    predicates, reasoning = finqa_gold_predicates(row)
    canonical = build_p_gold_from_raw("finqa_hard", predicates, "6")

    assert evaluate_finqa_program(steps, row["table"]) == 6
    assert len(canonical) == 6
    assert canonical[-1]["content"] == "24 / 4 = 6."
    assert canonical[-1]["metadata"]["is_final_answer"] is True
    assert reasoning[-1] == "24 / 4 = 6."


def test_finqa_question_hides_gold_annotations() -> None:
    row = _synthetic_finqa_row()
    question = format_finqa_question(
        row["pre_text"], row["table"], row["post_text"], row["qa"]["question"]
    )

    assert "Public report sentence." in question
    assert "revenue | 10 | 15" in question
    assert "gold_inds" not in question
    assert "add(10, 5)" not in question
    assert "Answer: 6" not in question


def test_finqa_hard650_has_long_validated_programs() -> None:
    instances = load_dataset("finqa_hard")

    assert len(instances) == 650
    assert len({instance.id for instance in instances}) == 650
    assert all(instance.metadata["program_step_count"] >= 3 for instance in instances)
    assert all(instance.metadata["program_step_count"] >= 5 for instance in instances[:100])
    assert all(instance.metadata["program_execution_validated"] for instance in instances)
    assert min(len(instance.gold_predicates) for instance in instances) >= 4
    assert mean(len(instance.gold_predicates) for instance in instances) >= 5.8
    assert all("program" not in instance.metadata for instance in instances)

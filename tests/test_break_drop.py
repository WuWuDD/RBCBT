from statistics import mean

from src.datasets.formatting import (
    break_qdmr_gold_predicates,
    format_break_drop_question,
)
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def test_break_qdmr_builds_ordered_predicates_with_one_final_answer() -> None:
    steps = [
        "players",
        "#1 who scored",
        "points of #2",
        "number of #3",
        "#1 who assisted",
        "number of #5",
        "difference of #4 and #6",
    ]
    operators = [
        "select",
        "filter",
        "project",
        "aggregate",
        "filter",
        "aggregate",
        "arithmetic",
    ]
    source, reasoning = break_qdmr_gold_predicates(steps, operators, "3")
    canonical = build_p_gold_from_raw("break_drop_hard", source, "3")

    assert len(canonical) == 8
    assert [item["metadata"]["p_gold_kind"] for item in canonical] == [
        *(["inference"] * 7),
        "answer",
    ]
    assert sum(item["metadata"]["is_final_answer"] for item in canonical) == 1
    assert canonical[1]["metadata"]["parent_step_indices"] == [1]
    assert canonical[-1]["content"] == "answer(3)"
    assert reasoning[-1] == "The answer is 3."


def test_break_drop_question_hides_gold_annotations() -> None:
    question = format_break_drop_question(
        "The home team scored 17 points and the visitors scored 10.",
        "How many more points did the home team score?",
    )

    assert "Passage:" in question
    assert "How many more points" in question
    assert "QDMR" not in question
    assert "gold" not in question.lower()
    assert "answer(7)" not in question


def test_break_drop_hard_has_dense_validated_gold_reasoning() -> None:
    instances = load_dataset("break_drop_hard")

    assert len(instances) == 500
    assert len({instance.id for instance in instances}) == 500
    assert all(instance.metadata["qdmr_step_count"] >= 6 for instance in instances)
    assert all(instance.metadata["qdmr_references_validated"] for instance in instances)
    assert all(instance.metadata["break_drop_alignment_validated"] for instance in instances)
    assert min(len(instance.gold_predicates) for instance in instances) >= 8
    assert mean(len(instance.gold_predicates) for instance in instances) >= 9.7
    assert all(
        sum(predicate["metadata"]["is_final_answer"] for predicate in instance.gold_predicates)
        == 1
        for instance in instances
    )

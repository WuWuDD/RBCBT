import math

from src.datasets.formatting import (
    format_multihiertt_question,
    multihiertt_gold_predicates,
    parse_multihiertt_program,
)
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def test_multihiertt_program_parser_resolves_dependencies_and_answer() -> None:
    steps = parse_multihiertt_program(
        "subtract(1733,1912), divide(#0,1912), add(const_1,#1), multiply(#2,1733)"
    )

    assert len(steps) == 4
    assert steps[1]["parent_step_indices"] == [1]
    assert steps[2]["parent_step_indices"] == [2]
    assert steps[3]["parent_step_indices"] == [3]
    assert math.isclose(steps[-1]["numeric_value"], 1570.7578451882844, rel_tol=1e-12)


def test_multihiertt_gold_predicates_use_only_official_annotations() -> None:
    row = {
        "paragraphs": ["A public paragraph."],
        "table_description": {
            "0-1-1": "Table 0 shows revenue in 2020 is 10.",
            "0-1-2": "Table 0 shows revenue in 2021 is 15.",
        },
        "qa": {
            "question": "What is the increase?",
            "answer": "5",
            "text_evidence": [0],
            "table_evidence": ["0-1-1", "0-1-2"],
            "program": "subtract(15,10)",
        },
    }

    predicates, reasoning = multihiertt_gold_predicates(row)
    canonical = build_p_gold_from_raw("multihiertt", predicates, "5")

    assert len(canonical) == 4
    assert [item["metadata"]["p_gold_kind"] for item in canonical] == [
        "premise",
        "premise",
        "premise",
        "inference",
    ]
    assert canonical[-1]["metadata"]["is_final_answer"] is True
    assert reasoning == ["Step 1: 15 - 10 = 5"]
    assert all("llm" not in item["metadata"]["derived_from"] for item in canonical)


def test_multihiertt_question_does_not_expose_gold_annotations() -> None:
    question = format_multihiertt_question(
        ["Public text."],
        {"0-1-1": "Public table cell."},
        "What follows?",
    )

    assert "Public text." in question
    assert "Public table cell." in question
    assert "What follows?" in question
    assert "gold_answer" not in question
    assert "table_evidence" not in question
    assert "program:" not in question.lower()


def test_duplicate_final_operation_is_deduplicated_but_remains_final() -> None:
    row = {
        "paragraphs": [],
        "table_description": {},
        "qa": {
            "answer": "13",
            "text_evidence": [],
            "table_evidence": [],
            "program": "add(13,0), add(#0,0)",
        },
    }

    predicates, _ = multihiertt_gold_predicates(row)
    canonical = build_p_gold_from_raw("multihiertt", predicates, "13")

    assert len(canonical) == 1
    assert canonical[0]["metadata"]["is_final_answer"] is True
    assert canonical[0]["metadata"]["step_index"] == 2


def test_multihiertt_hard100_is_valid_and_proof_heavy() -> None:
    instances = load_dataset("multihiertt_hard")
    counts = [len(instance.gold_predicates) for instance in instances]

    assert len(instances) == 100
    assert len({instance.id for instance in instances}) == 100
    assert counts == sorted(counts, reverse=True)
    assert sum(counts) / len(counts) >= 10
    assert all(instance.dataset == "multihiertt_hard" for instance in instances)
    assert all(instance.metadata["program_step_count"] >= 3 for instance in instances)
    assert all(instance.metadata["gold_evidence_count"] >= 4 for instance in instances)
    assert all(instance.metadata["program_answer_validated"] for instance in instances)
    assert all(
        sum(predicate["metadata"]["is_final_answer"] for predicate in instance.gold_predicates) == 1
        for instance in instances
    )

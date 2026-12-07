from src.datasets.formatting import format_r4c_question, r4c_gold_predicates
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def _synthetic_context() -> list[list[object]]:
    return [
        ["Alpha", ["Alpha was directed by Beta.", "Beta was born in Gamma."]],
        ["Gamma", ["Gamma is in Delta.", "Delta is part of Epsilon."]],
    ]


def _synthetic_reference() -> list[list[object]]:
    return [
        ["Alpha", 0, ["Alpha", "director", "Beta"]],
        ["Alpha", 1, ["Beta", "place of birth", "Gamma"]],
        ["Gamma", 0, ["Gamma", "country", "Delta"]],
        ["Gamma", 1, ["Delta", "part of", "Epsilon"]],
    ]


def test_r4c_question_hides_gold_annotations_and_answer() -> None:
    question = format_r4c_question(_synthetic_context(), "Where does the chain end?")

    assert "[Document 0 | Alpha]" in question
    assert "Where does the chain end?" in question
    assert "supporting_facts" not in question
    assert "reference" not in question.lower()
    assert "Epsilon is the answer" not in question


def test_r4c_gold_predicates_preserve_support_and_derivation() -> None:
    predicates, reasoning = r4c_gold_predicates(
        _synthetic_reference(), _synthetic_context(), "Epsilon", 2
    )
    canonical = build_p_gold_from_raw("r4c_hard", predicates, "Epsilon")

    assert len(canonical) == 9
    assert sum(item["metadata"]["p_gold_kind"] == "premise" for item in canonical) == 4
    assert sum(item["metadata"]["p_gold_kind"] == "inference" for item in canonical) == 4
    assert sum(item["metadata"]["p_gold_kind"] == "answer" for item in canonical) == 1
    assert sum(item["metadata"]["is_final_answer"] for item in canonical) == 1
    assert all(item["metadata"]["gold_reference_id"] == "ref2" for item in predicates)
    assert reasoning[-1] == "Therefore, the answer is Epsilon."


def test_r4c_hard100_is_proof_heavy_and_canonical() -> None:
    instances = load_dataset("r4c_hard")

    assert len(instances) == 100
    assert len({instance.id for instance in instances}) == 100
    assert all(instance.dataset == "r4c_hard" for instance in instances)
    assert all(instance.metadata["hotpot_level"] == "hard" for instance in instances)
    assert sum(instance.metadata["hotpot_type"] == "comparison" for instance in instances) == 5
    assert all(instance.metadata["reference_count"] == 3 for instance in instances)
    assert all(instance.metadata["selected_reference_steps"] >= 4 for instance in instances)
    assert all(len(instance.gold_predicates) >= 8 for instance in instances)
    assert all(
        sum(predicate["metadata"]["is_final_answer"] for predicate in instance.gold_predicates) == 1
        for instance in instances
    )

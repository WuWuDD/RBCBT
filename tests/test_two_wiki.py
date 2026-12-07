from src.datasets.formatting import format_two_wiki_question, two_wiki_gold_predicates
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def _synthetic_row() -> dict:
    return {
        "_id": "synthetic",
        "type": "bridge_comparison",
        "question": "Which person was born first?",
        "answer": "Person B",
        "context": [
            ["Film A", ["Film A was directed by Person A."]],
            ["Film B", ["Film B was directed by Person B."]],
            ["Person A", ["Person A was born in 1900."]],
            ["Person B", ["Person B was born in 1890."]],
        ],
        "supporting_facts": [["Film A", 0], ["Film B", 0], ["Person A", 0], ["Person B", 0]],
        "evidences": [
            ["Film A", "director", "Person A"],
            ["Film B", "director", "Person B"],
            ["Person A", "date of birth", "1900"],
            ["Person B", "date of birth", "1890"],
        ],
    }


def test_two_wiki_question_hides_gold_annotations_and_answer() -> None:
    row = _synthetic_row()
    question = format_two_wiki_question(row["context"], row["question"])

    assert "[Document 0 | Film A]" in question
    assert row["question"] in question
    assert "supporting_facts" not in question
    assert "evidences" not in question
    assert "Person B is the answer" not in question


def test_two_wiki_gold_predicates_use_official_support_and_evidence() -> None:
    row = _synthetic_row()
    predicates, reasoning = two_wiki_gold_predicates(row)
    canonical = build_p_gold_from_raw("2wiki_evidence_hard", predicates, row["answer"])

    assert len(canonical) == 9
    assert sum(item["metadata"]["p_gold_kind"] == "premise" for item in canonical) == 4
    assert sum(item["metadata"]["p_gold_kind"] == "inference" for item in canonical) == 4
    assert sum(item["metadata"]["p_gold_kind"] == "answer" for item in canonical) == 1
    assert sum(item["metadata"]["is_final_answer"] for item in canonical) == 1
    assert reasoning[-1] == "Therefore, the answer is Person B."


def test_two_wiki_hard100_is_evidence_heavy_and_canonical() -> None:
    instances = load_dataset("2wiki_evidence_hard")

    assert len(instances) == 100
    assert len({instance.id for instance in instances}) == 100
    assert all(instance.dataset == "2wiki_evidence_hard" for instance in instances)
    assert all(instance.metadata["question_type"] == "bridge_comparison" for instance in instances)
    assert all(instance.metadata["supporting_fact_count"] >= 4 for instance in instances)
    assert all(instance.metadata["evidence_count"] >= 4 for instance in instances)
    assert all(
        instance.metadata["hard_selection"]["excluded_unresolvable_candidate_count"] == 1
        for instance in instances
    )
    assert all(len(instance.gold_predicates) >= 9 for instance in instances)
    assert all(
        sum(predicate["metadata"]["is_final_answer"] for predicate in instance.gold_predicates) == 1
        for instance in instances
    )

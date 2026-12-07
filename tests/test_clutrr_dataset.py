from collections import Counter

from src.datasets.clutrr_builder import clutrr_gold_predicates
from src.datasets.formatting import format_clutrr_kinship_question
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def test_clutrr_proof_state_becomes_ordered_gold_predicates() -> None:
    row = {
        "query": "('Alice', 'Dora')",
        "target": "granddaughter",
        "proof_state": (
            "[{('Alice', 'granddaughter', 'Dora'): "
            "[('Alice', 'daughter', 'Cara'), ('Cara', 'daughter', 'Dora')]}, "
            "{('Alice', 'daughter', 'Cara'): "
            "[('Alice', 'daughter', 'Beth'), ('Beth', 'sister', 'Cara')]}]"
        ),
    }

    predicates, reasoning = clutrr_gold_predicates(row)
    canonical = build_p_gold_from_raw("clutrr_8to10_hard", predicates, "granddaughter")

    assert len(canonical) == 5
    assert [item["metadata"]["p_gold_kind"] for item in canonical] == [
        "premise",
        "premise",
        "premise",
        "inference",
        "inference",
    ]
    assert canonical[-1]["metadata"]["is_final_answer"] is True
    assert reasoning[-1] == "The kinship relation of Dora to Alice is granddaughter."


def test_clutrr_question_hides_target_and_proof() -> None:
    question = format_clutrr_kinship_question(
        "[Beth] is [Alice]'s daughter.", ("Alice", "Beth")
    )

    assert "What is the kinship relation of Beth to Alice?" in question
    assert "granddaughter" not in question
    assert "proof_state" not in question


def test_clutrr_hard100_is_interleaved_and_proof_dense() -> None:
    instances = load_dataset("clutrr_8to10_hard")
    hops = [instance.metadata["relation_hops"] for instance in instances]

    assert len(instances) == 100
    assert len({instance.id for instance in instances}) == 100
    assert Counter(hops) == {10: 34, 9: 33, 8: 33}
    assert hops[:9] == [10, 9, 8] * 3
    assert all(len(instance.gold_predicates) == 2 * hop - 1 for instance, hop in zip(instances, hops))
    assert all(instance.metadata["proof_validated"] for instance in instances)

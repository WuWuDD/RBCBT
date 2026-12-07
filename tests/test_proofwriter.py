from statistics import mean

from src.datasets.formatting import proofwriter_gold_predicates, proofwriter_reasoning_steps
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def _parsed_proofwriter_example() -> dict[str, str]:
    return {
        "context": (
            "sent1: Erin is furry. "
            "sent2: Erin is white. "
            "sent3: If something is furry and white then it is smart. "
            "sent4: Bob is quiet."
        ),
        "question": "Erin is smart.",
        "answer": "True",
        "proof": (
            "# sent3%int1 & sent1 sent2 ; with int1: unrelated. ; "
            "int1: malformed auxiliary."
        ),
    }


def test_proofwriter_gold_predicates_use_only_official_target_proof() -> None:
    parsed = _parsed_proofwriter_example()
    source = proofwriter_gold_predicates(parsed)
    canonical = build_p_gold_from_raw("proofwriter", source, parsed["answer"])

    assert [item["content"] for item in canonical] == [
        "Erin is furry.",
        "Erin is white.",
        "If something is furry and white then it is smart.",
        "answer(True)",
    ]
    assert [item["metadata"]["p_gold_kind"] for item in canonical] == [
        "premise",
        "premise",
        "inference",
        "answer",
    ]
    assert canonical[-1]["metadata"]["is_final_answer"] is True
    assert all("unrelated" not in item["content"] for item in canonical)
    assert all("Bob is quiet" not in item["content"] for item in canonical)


def test_proofwriter_reference_explanation_excludes_malformed_suffix() -> None:
    reasoning = proofwriter_reasoning_steps(_parsed_proofwriter_example())

    assert reasoning == [
        "Erin is furry.",
        "Erin is white.",
        "If something is furry and white then it is smart.",
        "The answer is True.",
    ]


def test_proofwriter_hard1000_is_proof_dense_and_canonical() -> None:
    normal = load_dataset("proofwriter", limit=1000)
    hard = load_dataset("proofwriter_hard")

    assert len(hard) == 1000
    assert len({instance.id for instance in hard}) == 1000
    assert all(instance.dataset == "proofwriter_hard" for instance in hard)
    assert all(
        instance.metadata["official_proof_rule_application_count"] >= 4
        for instance in hard
    )
    assert mean(len(instance.gold_predicates) for instance in hard) > mean(
        len(instance.gold_predicates) for instance in normal
    )
    assert all(len(instance.gold_predicates) > 1 for instance in hard)
    assert all(
        predicate["metadata"]["p_gold_schema"] == "dataset_canonical_v1"
        for instance in hard
        for predicate in instance.gold_predicates
    )

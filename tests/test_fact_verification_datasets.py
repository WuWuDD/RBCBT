from src.datasets.formatting import (
    feverous_gold_predicates,
    format_feverous_question,
    format_hover_question,
    hover_gold_predicates,
)
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def test_hover_format_and_gold_predicates_are_separated() -> None:
    question = format_hover_question(
        [("Alpha", "Alpha connects to Beta."), ("Noise", "An unrelated document.")],
        "Alpha connects to Gamma.",
    )
    assert "Alpha connects to Gamma." in question
    assert "Supported or Not Supported" in question
    assert "gold_premise" not in question

    source, reasoning = hover_gold_predicates(
        [
            {"title": "Alpha", "sentence_id": 0, "text": "Alpha connects to Beta."},
            {"title": "Beta", "sentence_id": 1, "text": "Beta connects to Gamma."},
        ],
        "Alpha connects to Gamma.",
        "Supported",
    )
    canonical = build_p_gold_from_raw("hover_4hop_hard", source, "Supported")
    assert len(canonical) == 3
    assert canonical[-1]["metadata"]["is_final_answer"] is True
    assert len(reasoning) == 3


def test_feverous_format_and_gold_predicates_are_separated() -> None:
    question = format_feverous_question(
        ["[Page | Example | Text]\nA sentence.", "[Page | Example | Table 0]\nA | 4"],
        "Example has value 4.",
    )
    assert "Example has value 4." in question
    assert "Supports or Refutes" in question
    assert "evidence_id" not in question

    source, reasoning = feverous_gold_predicates(
        [
            {
                "evidence_id": "Example_sentence_0",
                "title": "Example",
                "evidence_type": "sentence",
                "text": "Example: A sentence.",
            },
            {
                "evidence_id": "Example_cell_0_1_1",
                "title": "Example",
                "evidence_type": "cell",
                "text": "Example; column A; cell value: 4.",
            },
        ],
        "Example has value 4.",
        "Supports",
    )
    canonical = build_p_gold_from_raw("feverous_hybrid_hard", source, "Supports")
    assert len(canonical) == 3
    assert canonical[-1]["metadata"]["is_final_answer"] is True
    assert len(reasoning) == 3


def test_hover_hard500_uses_official_four_hop_evidence() -> None:
    instances = load_dataset("hover_4hop_hard")
    assert len(instances) == 500
    assert len({instance.id for instance in instances}) == 500
    assert len({instance.metadata["source_hotpotqa_id"] for instance in instances}) == 500
    assert all(instance.metadata["num_hops"] == 4 for instance in instances)
    assert all(instance.metadata["context_document_count"] == 10 for instance in instances)
    assert all(len(instance.gold_predicates) >= 5 for instance in instances)
    assert all(instance.gold_answer in {"Supported", "Not Supported"} for instance in instances)


def test_feverous_hard500_uses_hybrid_official_evidence() -> None:
    instances = load_dataset("feverous_hybrid_hard")
    assert len(instances) == 500
    assert len({instance.id for instance in instances}) == 500
    assert all(instance.metadata["evidence_unit_count"] >= 6 for instance in instances)
    assert all(instance.metadata["evidence_sentence_count"] >= 1 for instance in instances)
    assert all(instance.metadata["evidence_cell_count"] >= 1 for instance in instances)
    assert all(len(instance.gold_predicates) >= 7 for instance in instances)
    assert all(instance.gold_answer in {"Supports", "Refutes"} for instance in instances)

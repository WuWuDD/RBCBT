from src.datasets.formatting import (
    format_musique_question,
    musique_gold_predicates,
)
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def _synthetic_musique_row() -> dict:
    answers = ["Alpha", "U.K.", "Gamma", "Delta"]
    paragraphs = [
        {
            "idx": index,
            "title": f"Title {index}",
            "paragraph_text": (
                "An unrelated sentence. The U.K. and U.S. recognized the government early."
                if index == 1
                else f"The supported answer is {answer}."
            ),
            "is_supporting": True,
        }
        for index, answer in enumerate(answers)
    ]
    return {
        "id": "4hop_synthetic",
        "question": "What is the final answer?",
        "answer": "Delta",
        "answer_aliases": [],
        "answerable": True,
        "paragraphs": paragraphs,
        "question_decomposition": [
            {"id": 1, "question": "First?", "answer": "Alpha", "paragraph_support_idx": 0},
            {"id": 2, "question": "What follows #1?", "answer": "U.K.", "paragraph_support_idx": 1},
            {"id": 3, "question": "What follows #2?", "answer": "Gamma", "paragraph_support_idx": 2},
            {"id": 4, "question": "What follows #3?", "answer": "Delta", "paragraph_support_idx": 3},
        ],
    }


def test_musique_predicates_resolve_chain_without_broken_abbreviations() -> None:
    predicates, reasoning = musique_gold_predicates(_synthetic_musique_row())
    canonical = build_p_gold_from_raw("musique_4hop", predicates, "Delta")

    assert len(canonical) == 8
    assert sum(item["metadata"]["p_gold_kind"] == "premise" for item in canonical) == 4
    assert sum(item["metadata"]["p_gold_kind"] == "inference" for item in canonical) == 4
    assert sum(item["metadata"]["is_final_answer"] for item in canonical) == 1
    assert canonical[2]["content"] == "The U.K. and U.S. recognized the government early."
    assert "Alpha" in canonical[3]["content"]
    assert reasoning[-1] == "The answer to 'What follows Gamma?' is 'Delta'."


def test_musique_question_hides_support_and_decomposition_annotations() -> None:
    row = _synthetic_musique_row()
    question = format_musique_question(row["paragraphs"], row["question"])

    assert "[Paragraph 0 | Title 0]" in question
    assert row["question"] in question
    assert "is_supporting" not in question
    assert "question_decomposition" not in question
    assert "paragraph_support_idx" not in question


def test_musique_4hop_is_merged_deduplicated_and_canonical() -> None:
    instances = load_dataset("musique_4hop")

    assert len(instances) == 1580
    assert len({instance.id for instance in instances}) == 1580
    assert {instance.metadata["source_split"] for instance in instances} == {"train", "dev"}
    assert all(instance.metadata["hop_count"] == 4 for instance in instances)
    assert all(instance.metadata["final_answer_validated"] for instance in instances)
    assert all(len(instance.gold_predicates) == 8 for instance in instances)
    assert all(
        sum(predicate["metadata"]["p_gold_kind"] == "premise" for predicate in instance.gold_predicates) == 4
        for instance in instances
    )
    assert all(
        sum(predicate["metadata"]["p_gold_kind"] == "inference" for predicate in instance.gold_predicates) == 4
        for instance in instances
    )
    assert all(
        sum(predicate["metadata"]["is_final_answer"] for predicate in instance.gold_predicates) == 1
        for instance in instances
    )

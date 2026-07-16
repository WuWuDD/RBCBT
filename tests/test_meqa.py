from src.datasets.formatting import format_meqa_question, meqa_gold_predicates


def test_meqa_question_excludes_answer_chain() -> None:
    question = format_meqa_question("A report says a drone was shot down.", "What was destroyed?")
    assert "Context:" in question
    assert "Question: What was destroyed?" in question
    assert "#1" not in question


def test_meqa_gold_predicates_preserve_step_dependencies() -> None:
    predicates = meqa_gold_predicates(
        [
            "What event contains drone is the Artifact? shot down@473",
            "What event when #1 has a Artifact? destroyed",
            "What was affected in the #2? drone",
        ]
    )
    assert len(predicates) == 5
    assert predicates[0]["metadata"]["conclusion_text"] == "shot down"
    assert predicates[1]["metadata"]["parent_step_index"] == 1
    assert predicates[-1]["metadata"]["parent_step_indices"] == [2]

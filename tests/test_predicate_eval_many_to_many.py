import json

from src.evaluation.predicate_eval import evaluate_predicate_sets, evaluate_predicates
from src.predicates.predicate import Predicate


def _predicate(predicate_id: str, content: str) -> Predicate:
    return Predicate(predicate_id, "semantic", content, "test")


def test_exact_matching_allows_many_to_many_overlap() -> None:
    extracted = [_predicate("p1", "same fact"), _predicate("p2", "same fact")]
    gold = [
        {"id": "g1", "content": "same fact"},
        {"id": "g2", "content": "same fact"},
    ]

    result = evaluate_predicates(extracted, gold)

    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert len(result["matches"]) == 4


class FakeLLM:
    mock = False

    def generate(self, prompt: str) -> str:
        assert "Task context:\nTask" in prompt
        return json.dumps(
            {
                "P_raw": [
                    {"extracted_id": "p1", "gold_index": 0},
                    {"extracted_id": "p1", "gold_index": 1},
                    {"extracted_id": "p2", "gold_index": 1},
                ],
                "P_ess": [
                    {"extracted_id": "e1", "gold_index": 0},
                    {"extracted_id": "e1", "gold_index": 1},
                ],
            }
        )


class FakePrompts:
    def format(self, name: str, **kwargs: str) -> str:
        assert name == "predicate_match_sets_batch"
        return (
            f"Task context:\n{kwargs['question']}\n"
            f"{kwargs['raw_predicates']}\n"
            f"{kwargs['essential_predicates']}\n"
            f"{kwargs['gold_predicates']}"
        )


def test_batch_llm_matching_scores_existential_overlap() -> None:
    raw = [_predicate("p1", "raw one"), _predicate("p2", "raw two")]
    essential = [_predicate("e1", "essential summary")]
    gold = [
        {"id": "g1", "content": "gold one"},
        {"id": "g2", "content": "gold two"},
    ]

    result = evaluate_predicate_sets(
        raw,
        essential,
        gold,
        llm=FakeLLM(),
        prompts=FakePrompts(),
        question="Task",
    )

    assert result["P_raw"]["precision"] == 1.0
    assert result["P_raw"]["recall"] == 1.0
    assert result["P_ess"]["precision"] == 1.0
    assert result["P_ess"]["recall"] == 1.0
    assert len(result["P_raw"]["matches"]) == 3
    assert len(result["P_ess"]["matches"]) == 2

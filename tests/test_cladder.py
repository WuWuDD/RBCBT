from collections import Counter

from src.datasets.formatting import cladder_gold_predicates, format_cladder_question
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def _reasoning() -> dict[str, str]:
    return {
        "step0": "Let X = treatment; Y = outcome.",
        "step1": "X->M,M->Y",
        "step2": "E[Y_{X=1} - Y_{X=0}]",
        "step3": "sum_m P(m|X=1)[P(Y=1|X=1,m)-P(Y=1|X=0,m)]",
        "step4": "P(M=1|X=1)=0.6\nP(Y=1|X=1,M=1)=0.8",
        "step5": "0.6 * 0.8 = 0.48",
        "end": "0.48 > 0",
    }


def test_cladder_reasoning_becomes_structured_gold_predicates() -> None:
    predicates, reasoning = cladder_gold_predicates(_reasoning())
    canonical = build_p_gold_from_raw("cladder_rung3", predicates, "Yes")

    assert len(predicates) == 10
    assert len(reasoning) == 7
    assert sum(item["metadata"]["p_gold_kind"] == "premise" for item in canonical) == 7
    assert sum(item["metadata"]["p_gold_kind"] == "inference" for item in canonical) == 3
    assert sum(item["metadata"]["is_final_answer"] for item in canonical) == 1
    assert canonical[-1]["content"] == "0.48 > 0"


def test_cladder_question_hides_gold_trace_and_answer() -> None:
    question = format_cladder_question(
        "For treated people, the probability of recovery is 80%.",
        "Would treatment increase recovery?",
    )

    assert "probability of recovery is 80%" in question
    assert "Would treatment increase recovery?" in question
    assert "step0" not in question
    assert "groundtruth" not in question
    assert "Answer: Yes" not in question


def test_cladder_rung3_and_hard100_are_valid_and_balanced() -> None:
    full = load_dataset("cladder_rung3")
    hard = load_dataset("cladder_rung3_hard")

    assert len(full) == 3982
    assert len(hard) == 100
    assert len({instance.id for instance in hard}) == 100
    assert len({instance.metadata["model_id"] for instance in hard}) == 100
    assert Counter(instance.metadata["query_type"] for instance in hard) == {
        "ett": 25,
        "nde": 25,
        "nie": 25,
        "det-counterfactual": 25,
    }
    assert [instance.metadata["query_type"] for instance in hard[:8]] == [
        "ett",
        "nde",
        "nie",
        "det-counterfactual",
    ] * 2
    assert Counter(instance.metadata["query_type"] for instance in hard[:20]) == {
        "ett": 5,
        "nde": 5,
        "nie": 5,
        "det-counterfactual": 5,
    }
    assert min(len(instance.gold_predicates) for instance in hard) >= 16
    assert all(instance.dataset == "cladder_rung3_hard" for instance in hard)
    assert all(instance.metadata["rung"] == 3 for instance in hard)
    assert all(instance.metadata["groundtruth_trace_validated"] for instance in hard)
    assert all(
        sum(predicate["metadata"]["is_final_answer"] for predicate in instance.gold_predicates) == 1
        for instance in hard
    )

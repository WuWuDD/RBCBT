import json
import re

from src.evaluation.explanation_judge import ExplanationJudge
from src.llm.prompts import PromptLibrary


class FakeLLM:
    mock = False

    def __init__(self) -> None:
        self.prompts = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        labels = re.findall(r"\[(Explanation \d+)\]", prompt)
        return json.dumps(
            {
                "scores": {
                    label: {
                        "clarity": 70 + index,
                        "completeness": 80 + index,
                        "coherence": 90 + index,
                        "faithfulness": 100,
                        "overall": 0,
                    }
                    for index, label in enumerate(labels)
                }
            }
        )


class FakePrompts:
    def __init__(self) -> None:
        self.calls = []

    def format(self, name: str, **kwargs: str) -> str:
        assert name == "llm_judge"
        self.calls.append(kwargs)
        return kwargs["explanations"]


def test_overall_is_computed_from_rubric_scores_not_llm_output() -> None:
    llm = FakeLLM()
    judge = ExplanationJudge(llm, FakePrompts())
    result = judge.score_single("question", "explanation", label="R_star_final")
    assert result["label"] == "R_star_final"
    assert result["scores"]["overall"] == 85


def test_judge_prompt_uses_anonymous_explanation_labels() -> None:
    llm = FakeLLM()
    judge = ExplanationJudge(llm, FakePrompts())
    result = judge.score_explanations("question", {"R_star_final": "rstar text"})
    assert "R_star_final" not in llm.prompts[0]
    assert "[Explanation 1]" in llm.prompts[0]
    assert "R_star_final" in result
    assert result["R_star_final"]["label"] == "R_star_final"


def test_fixed_judge_order_is_configurable() -> None:
    llm = FakeLLM()
    judge = ExplanationJudge(
        llm,
        FakePrompts(),
        {"explanation_order": ["R_star_final", "R_A_direct"]},
    )
    result = judge.score_explanations("question", {"R_A_direct": "ra", "R_star_final": "rs"})
    assert llm.prompts[0].index("rs") < llm.prompts[0].index("ra")
    assert result["R_star_final"]["scores"]["clarity"] == 70
    assert result["R_A_direct"]["scores"]["clarity"] == 71


def test_random_order_average_runs_multiple_anonymous_orders() -> None:
    llm = FakeLLM()
    judge = ExplanationJudge(
        llm,
        FakePrompts(),
        {
            "explanation_order": ["R_A_direct", "R_B_code", "R_C_ast", "R_star_final"],
            "randomize_order": True,
            "random_order_repeats": 4,
            "random_order_seed": 7,
        },
    )
    result = judge.score_explanations(
        "question",
        {"R_A_direct": "ra", "R_B_code": "rb", "R_C_ast": "rc", "R_star_final": "rs"},
    )
    assert len(llm.prompts) == 4
    assert all("R_star_final" not in prompt for prompt in llm.prompts)
    assert set(result) == {"R_A_direct", "R_B_code", "R_C_ast", "R_star_final"}
    assert all(item["judge_order_mode"] == "randomized_average" for item in result.values())
    assert all(item["judge_passes"] == 4 for item in result.values())
    assert all(isinstance(item["scores"]["overall"], float) for item in result.values())


def test_active_judge_prompt_excludes_reference_material() -> None:
    llm = FakeLLM()
    judge = ExplanationJudge(llm, PromptLibrary("configs/prompts.yaml"))

    judge.score_single(
        "question",
        "explanation",
        label="R_star_final",
        reference_answer="benchmark answer",
        reference_reasoning=["premise", "bridge", "conclusion"],
    )

    assert "benchmark answer" not in llm.prompts[0]
    assert "premise" not in llm.prompts[0]
    assert "Reference answer:" not in llm.prompts[0]


def test_reference_material_is_not_interpolated_into_judge_prompt() -> None:
    llm = FakeLLM()
    prompts = FakePrompts()
    judge = ExplanationJudge(llm, prompts)

    judge.score_single(
        "question",
        "explanation",
        label="R_star_final",
        reference_answer="benchmark answer",
        reference_reasoning=["premise", "bridge", "conclusion"],
    )

    assert "reference_answer" not in prompts.calls[0]
    assert "reference_reasoning" not in prompts.calls[0]
    assert "R_star_final" not in prompts.calls[0]["explanations"]

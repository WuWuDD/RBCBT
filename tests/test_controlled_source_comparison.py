from src.evaluation.controlled_source_comparison import (
    ControlledSourceGenerator,
    source_material_for,
    summarize_controlled_comparison,
)
from src.llm.prompts import PromptLibrary


class FakeLLM:
    def __init__(self) -> None:
        self.calls = []

    def generate(self, prompt, **kwargs):
        self.calls.append(prompt)
        if "Construct a private reasoning plan" in prompt:
            return '{"ordered_steps":[{"step_id":"s1","claim":"A supports B","depends_on_steps":[]}],"answer_support_steps":["s1"]}'
        return '{"final_explanation":"A supports B, so the answer is B."}'


def test_generator_uses_exactly_two_calls_and_hides_source_from_writer():
    llm = FakeLLM()
    generator = ControlledSourceGenerator(
        llm,
        PromptLibrary("configs/prompts_controlled_source.yaml"),
    )
    result = generator.generate("Question?", "B", [{"secret_source": "A"}])
    assert result["explanation"].endswith("B.")
    assert len(llm.calls) == 2
    assert "secret_source" in llm.calls[0]
    assert "secret_source" not in llm.calls[1]


def test_source_material_uses_saved_artifacts():
    row = {
        "essential_predicates": [{"id": "e1"}],
        "raw_predicates": [{"id": "p1"}],
        "code_reasoning_spec": {"ordered_steps": [{"step_id": "s1"}]},
    }
    assert source_material_for(row, "selected") == [{"id": "e1"}]
    assert source_material_for(row, "raw") == [{"id": "p1"}]
    assert source_material_for(row, "specification")["ordered_steps"]
    assert source_material_for(row, "no_source") == []


def test_summary_computes_selected_minus_baseline():
    generation = [
        {
            "id": "x",
            "conditions": {
                "selected": {"status": "complete"},
                "specification": {"status": "complete"},
            },
        }
    ]
    judged = [
        {
            "id": "x",
            "scores": {
                "selected": {"scores": {"clarity": 90, "completeness": 90, "coherence": 90, "faithfulness": 90, "overall": 90}},
                "specification": {"scores": {"clarity": 80, "completeness": 80, "coherence": 80, "faithfulness": 80, "overall": 80}},
            },
        }
    ]
    summary = summarize_controlled_comparison(
        generation,
        judged,
        [],
        ["selected", "specification"],
        {"bootstrap_samples": 100, "permutation_samples": 100},
    )
    comparison = summary["judge"]["comparisons"]["specification"]["overall"]
    assert comparison["mean_delta"] == 10
    assert comparison["wins"] == 1

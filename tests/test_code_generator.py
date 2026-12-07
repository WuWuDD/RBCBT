import json

from src.codegen.generator import CodeGenerator
from src.llm.prompts import PromptLibrary


class _SequenceLLM:
    mock = False

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        self.prompts.append(prompt)
        return self.responses.pop(0)


def test_default_prompt_uses_four_field_reasoning_specification() -> None:
    specification = {
        "target": "the requested sum",
        "proposed_answer": 5,
        "ordered_steps": [
            {"step_id": "s1", "role": "premise", "claim": "Start from 3.", "depends_on_steps": []},
            {"step_id": "s2", "role": "derived_conclusion", "claim": "Add 2 to obtain 5.", "depends_on_steps": ["s1"]},
        ],
        "answer_support_steps": ["s2"],
    }
    llm = _SequenceLLM([
        json.dumps(specification),
        "initial = 3\nincrement = 2\ntotal = initial + increment\nanswer = total",
    ])
    generator = CodeGenerator(llm, PromptLibrary("configs/prompts.yaml"))

    code = generator.generate_code("What is 3 + 2?")

    assert code.endswith("answer = total")
    assert tuple(generator.last_reasoning_spec or {}) == (
        "target",
        "proposed_answer",
        "ordered_steps",
        "answer_support_steps",
    )
    assert len(llm.prompts) == 2
    assert "Reasoning specification" in llm.prompts[1]

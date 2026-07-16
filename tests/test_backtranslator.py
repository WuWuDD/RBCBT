import json

from src.explanations.backtranslator import BackTranslator
from src.llm.prompts import PromptLibrary
from src.predicates.predicate import Predicate


class SequenceLLM:
    mock = False

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        return self.responses.pop(0)


def test_rstar_artifacts_account_for_every_pess_id() -> None:
    plan = {
        "global_strategy": "Follow the causal chain.",
        "ordered_steps": [
            {"step_id": "s1", "claim": "Use the fact.", "support_ids": ["p0001"], "source_hint": "P_ess"}
        ],
        "conflicts": [],
        "redundant_predicate_ids": ["p0002"],
    }
    final = {
        "final_explanation": "The fact supports the conclusion.",
        "used_predicate_ids": ["p0001"],
        "omitted_predicate_ids": ["p0002"],
    }
    translator = BackTranslator(
        SequenceLLM([json.dumps(plan), json.dumps(final)]),
        PromptLibrary("configs/prompts.yaml"),
    )
    predicates = [
        Predicate("p0001", "fact", "fact(a)", "ast"),
        Predicate("p0002", "runtime_value", "runtime_value(a, True)", "execution"),
    ]

    bundle = translator.generate_bundle("Task", predicates)
    assert bundle["evidence_plan"]["predicate_accounting"]["complete"] is True
    assert bundle["evidence_plan"]["predicate_accounting"]["unaccounted_predicate_ids"] == []
    assert bundle["final"]["predicate_accounting"]["complete"] is True
    assert bundle["final"]["predicate_accounting"]["unaccounted_predicate_ids"] == []

def test_rstar_predicate_text_includes_merged_execution_value() -> None:
    translator = BackTranslator(SequenceLLM([]), PromptLibrary("configs/prompts.yaml"))
    predicate = Predicate(
        "p0001",
        "assign",
        "assign(conclusion, premise)",
        "ast",
        line_no=2,
        variables=["conclusion"],
        depends_on=["premise"],
        metadata={"target": "conclusion", "execution_value": True},
    )

    formatted = translator._format_predicates([predicate])

    assert "content=assign(conclusion, premise)" in formatted
    assert "execution_value=true" in formatted


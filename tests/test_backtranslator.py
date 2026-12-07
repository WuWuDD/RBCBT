import json

from src.explanations.backtranslator import BackTranslator
from src.llm.prompts import PromptLibrary
from src.predicates.predicate import Predicate


class SequenceLLM:
    mock = False

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        self.prompts.append(prompt)
        return self.responses.pop(0)


def test_rstar_artifacts_account_for_every_pess_id() -> None:
    plan = {
        "global_strategy": "Follow the causal chain.",
        "ordered_steps": [
            {"step_id": "s1", "claim": "Use the fact.", "role": "core", "support_ids": ["p0001"]},
            {"step_id": "s2", "claim": "Add context.", "role": "supporting", "support_ids": ["p0002"]},
        ],
        "conflicts": [],
        "redundant_predicate_ids": ["p0003"],
    }
    final = {
        "final_explanation": "The fact supports the conclusion.",
        "used_predicate_ids": ["p0001"],
        "omitted_predicate_ids": ["p0002", "p0003"],
        "core_claim_evidence": {"p0001": "The fact"},
    }
    translator = BackTranslator(
        SequenceLLM([json.dumps(plan), json.dumps(final)]),
        PromptLibrary("configs/prompts.yaml"),
    )
    predicates = [
        Predicate("p0001", "fact", "fact(a)", "ast"),
        Predicate("p0002", "fact", "context(a)", "ast"),
        Predicate("p0003", "runtime_value", "runtime_value(a, True)", "execution"),
    ]

    bundle = translator.generate_bundle("Task", predicates)
    assert bundle["evidence_plan"]["predicate_accounting"]["complete"] is True
    assert bundle["evidence_plan"]["predicate_accounting"]["unaccounted_predicate_ids"] == []
    assert bundle["final"]["predicate_accounting"]["complete"] is True
    assert bundle["final"]["predicate_accounting"]["unaccounted_predicate_ids"] == []

def test_runtime_answer_is_in_both_rstar_prompts() -> None:
    plan = {"ordered_steps": [], "redundant_predicate_ids": []}
    final = {
        "final_explanation": "Paris is the executed answer.",
        "used_predicate_ids": [],
        "omitted_predicate_ids": [],
        "core_claim_evidence": {},
    }
    llm = SequenceLLM([json.dumps(plan), json.dumps(final)])
    translator = BackTranslator(llm, PromptLibrary("configs/prompts.yaml"))

    translator.generate_bundle("Task", [], runtime_answer={"value": "Paris"})

    assert len(llm.prompts) == 2
    assert all("Program execution answer a:" in prompt for prompt in llm.prompts)
    assert all('{"value": "Paris"}' in prompt for prompt in llm.prompts)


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

    assert 'variables=["conclusion"]' in formatted
    assert 'depends_on=["premise"]' in formatted


def test_rstar_predicate_text_marks_answer_dependency_path() -> None:
    translator = BackTranslator(SequenceLLM([]), PromptLibrary("configs/prompts.yaml"))
    predicates = [
        Predicate("p0001", "fact", "fact(premise)", "ast", variables=["premise"], metadata={"target": "premise"}),
        Predicate("p0002", "assign", "assign(conclusion, premise)", "ast", variables=["conclusion"], depends_on=["premise"], metadata={"target": "conclusion"}),
        Predicate("p0003", "answer", "assign(answer, conclusion)", "ast", variables=["answer"], depends_on=["conclusion"], metadata={"target": "answer"}),
    ]

    formatted = translator._format_predicates(predicates)
    lines = {line.split(";", 1)[0]: line for line in formatted.splitlines()}
    assert "on_answer_path=true" in lines["- id=p0001"]
    assert "answer_distance=2" in lines["- id=p0001"]
    assert "code_role_hint=core_bridge" in lines["- id=p0002"]
    assert "answer_distance=1" in lines["- id=p0002"]
    assert "code_role_hint=answer" in lines["- id=p0003"]


def test_rstar_records_duplicate_plan_references_without_rejecting_result() -> None:
    plan = {
        "global_strategy": "Follow the chain.",
        "ordered_steps": [
            {"step_id": "s1", "claim": "First.", "role": "core", "support_ids": ["p0001"]},
            {"step_id": "s2", "claim": "Again.", "role": "supporting", "support_ids": ["p0001"]},
        ],
        "conflicts": [],
        "redundant_predicate_ids": [],
    }
    translator = BackTranslator(
        SequenceLLM(
            [
                json.dumps(plan),
                json.dumps(
                    {
                        "final_explanation": "The fact supports the conclusion.",
                        "used_predicate_ids": ["p0001"],
                        "omitted_predicate_ids": [],
                        "core_claim_evidence": {"p0001": "The fact"},
                    }
                ),
            ]
        ),
        PromptLibrary("configs/prompts.yaml"),
    )

    bundle = translator.generate_bundle("Task", [Predicate("p0001", "fact", "fact(a)", "ast")])

    assert bundle["final_explanation"] == "The fact supports the conclusion."
    assert bundle["evidence_plan"]["predicate_accounting"]["complete"] is False
    assert bundle["evidence_plan"]["predicate_accounting"]["multiply_classified_predicate_ids"] == ["p0001"]


def test_rstar_accepts_semantic_evidence_that_is_not_an_exact_substring() -> None:
    plan = {
        "ordered_steps": [
            {"step_id": "s1", "claim": "Use the fact.", "role": "core", "support_ids": ["p0001"]},
        ],
        "redundant_predicate_ids": [],
    }
    final = {
        "final_explanation": "The burning of fossil fuels affects the atmosphere.",
        "used_predicate_ids": ["p0001"],
        "omitted_predicate_ids": [],
        "core_claim_evidence": {"p0001": "Burning fossil fuels affects the atmosphere."},
    }
    translator = BackTranslator(
        SequenceLLM([json.dumps(plan), json.dumps(final)]),
        PromptLibrary("configs/prompts.yaml"),
    )

    bundle = translator.generate_bundle("Task", [Predicate("p0001", "fact", "fact(a)", "ast")])

    assert bundle["final_explanation"] == final["final_explanation"]


def test_no_pess_ablation_skips_evidence_plan() -> None:
    llm = SequenceLLM([json.dumps({"final_explanation": "A direct fused explanation."})])
    translator = BackTranslator(llm, PromptLibrary("configs/prompts.yaml"))

    bundle = translator.generate_without_predicates("Task", "RA", "RB", "RC")

    assert bundle["final_explanation"] == "A direct fused explanation."
    assert bundle["evidence_plan"] is None
    assert len(llm.prompts) == 1
    assert "Essential predicates" not in llm.prompts[0]
    assert "Evidence plan:" not in llm.prompts[0]

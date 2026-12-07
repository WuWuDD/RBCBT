from typing import Any

from src.evaluation.explanation_judge import ExplanationJudge
from src.explanations.backtranslator import BackTranslator
from src.predicates.predicate import Predicate


ABLATIONS = {
    # Leave-one-source-out conditions: regenerate Rstar after removing one input source.
    "minus_P_ess": ("R_A", "R_B", "R_C"),
    "minus_R_A": ("P_ess", "R_B", "R_C"),
    "minus_R_B": ("P_ess", "R_A", "R_C"),
    "minus_R_C": ("P_ess", "R_A", "R_B"),
    # Focused source checks.
    "P_ess_only": ("P_ess",),
    "P_raw_instead_of_P_ess": ("P_raw", "R_A", "R_B", "R_C"),
}


def generate_ablation_explanations(
    backtranslator: BackTranslator,
    question: str,
    predicates: list[Predicate],
    raw_predicates: list[Predicate],
    R_A: str,
    R_B: str,
    R_C: str,
    R_star: str,
    runtime_answer: Any = "",
) -> dict[str, Any]:
    outputs: dict[str, Any] = {
        "Rstar_complete": {
            "label": "Rstar_complete",
            "explanation": R_star,
            "included_sources": ["P_ess", "R_A", "R_B", "R_C"],
        }
    }
    for name, parts in ABLATIONS.items():
        if name == "minus_P_ess":
            explanation = str(
                backtranslator.generate_without_predicates(question, R_A, R_B, R_C, runtime_answer=runtime_answer)["final_explanation"]
            ).strip()
            generation_mode = "single_pass_final_without_evidence_plan"
        else:
            use_predicates = raw_predicates if "P_raw" in parts else predicates
            explanation = backtranslator.generate(
                question,
                use_predicates,
                R_A=R_A if "R_A" in parts else "",
                R_B=R_B if "R_B" in parts else "",
                R_C=R_C if "R_C" in parts else "",
                runtime_answer=runtime_answer,
            )
            generation_mode = "evidence_plan_then_final"
        outputs[name] = {
            "label": name,
            "explanation": explanation,
            "included_sources": list(parts),
            "generation_mode": generation_mode,
        }
    return outputs


def judge_ablation_explanations(
    judge: ExplanationJudge,
    question: str,
    outputs: dict[str, Any],
    reference_answer: Any = "",
    reference_reasoning: Any = "",
) -> dict[str, Any]:
    explanations = {
        name: str(row.get("explanation", ""))
        for name, row in outputs.items()
        if isinstance(row, dict) and row.get("explanation") is not None
    }
    scores = judge.score_explanations(
        question, explanations, reference_answer, reference_reasoning
    )
    for name, row in outputs.items():
        if isinstance(row, dict):
            row["score"] = scores.get(name)
    return outputs


def run_ablation(
    backtranslator: BackTranslator,
    judge: ExplanationJudge,
    question: str,
    predicates: list[Predicate],
    raw_predicates: list[Predicate],
    R_A: str,
    R_B: str,
    R_C: str,
    R_star: str,
    reference_answer: Any = "",
    reference_reasoning: Any = "",
    runtime_answer: Any = "",
) -> dict[str, Any]:
    outputs = generate_ablation_explanations(
        backtranslator, question, predicates, raw_predicates, R_A, R_B, R_C, R_star, runtime_answer=runtime_answer
    )
    return judge_ablation_explanations(
        judge, question, outputs, reference_answer, reference_reasoning
    )

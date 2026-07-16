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
}


def generate_ablation_explanations(
    backtranslator: BackTranslator,
    question: str,
    predicates: list[Predicate],
    R_A: str,
    R_B: str,
    R_C: str,
    R_star: str,
) -> dict[str, Any]:
    outputs: dict[str, Any] = {
        "Rstar_complete": {
            "label": "Rstar_complete",
            "explanation": R_star,
            "included_sources": ["P_ess", "R_A", "R_B", "R_C"],
        }
    }
    for name, parts in ABLATIONS.items():
        use_predicates = predicates if "P_ess" in parts else []
        explanation = backtranslator.generate(
            question,
            use_predicates,
            R_A=R_A if "R_A" in parts else "",
            R_B=R_B if "R_B" in parts else "",
            R_C=R_C if "R_C" in parts else "",
        )
        outputs[name] = {
            "label": name,
            "explanation": explanation,
            "included_sources": list(parts),
        }
    return outputs


def judge_ablation_explanations(
    judge: ExplanationJudge,
    question: str,
    outputs: dict[str, Any],
) -> dict[str, Any]:
    explanations = {
        name: str(row.get("explanation", ""))
        for name, row in outputs.items()
        if isinstance(row, dict) and row.get("explanation") is not None
    }
    scores = judge.score_explanations(question, explanations)
    for name, row in outputs.items():
        if isinstance(row, dict):
            row["score"] = scores.get(name)
    return outputs


def run_ablation(
    backtranslator: BackTranslator,
    judge: ExplanationJudge,
    question: str,
    predicates: list[Predicate],
    R_A: str,
    R_B: str,
    R_C: str,
    R_star: str,
) -> dict[str, Any]:
    outputs = generate_ablation_explanations(backtranslator, question, predicates, R_A, R_B, R_C, R_star)
    return judge_ablation_explanations(judge, question, outputs)

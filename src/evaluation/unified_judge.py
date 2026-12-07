from copy import deepcopy
from typing import Any

from src.evaluation.explanation_judge import ExplanationJudge


MAIN_LABELS = ("R_A_direct", "R_B_code", "R_C_ast", "R_star_final")
ABLATION_LABELS = (
    "Rstar_complete",
    "minus_P_ess",
    "minus_R_A",
    "minus_R_B",
    "minus_R_C",
    "P_ess_only",
    "P_raw_instead_of_P_ess",
)


def judge_unified_row(
    main_row: dict[str, Any],
    ablation_row: dict[str, Any],
    judge: ExplanationJudge,
) -> dict[str, Any]:
    """Score main and ablation explanations in one anonymous candidate panel."""
    ablation = ablation_row.get("ablation")
    if not isinstance(ablation, dict):
        raise ValueError(f"Missing ablation explanations for id={main_row.get('id')}")

    complete = ablation.get("Rstar_complete")
    if not isinstance(complete, dict):
        raise ValueError(f"Missing Rstar_complete for id={main_row.get('id')}")
    main_rstar = str(main_row.get("R_star", "")).strip()
    complete_rstar = str(complete.get("explanation", "")).strip()
    if not main_rstar or main_rstar != complete_rstar:
        raise ValueError(f"Rstar_complete does not exactly match main R_star for id={main_row.get('id')}")

    candidates = {
        "R_A_direct": str(main_row.get("R_A", "")),
        "R_B_code": str(main_row.get("R_B", "")),
        "R_C_ast": str(main_row.get("R_C", "")),
        "R_star_final": main_rstar,
    }
    for label in ABLATION_LABELS[1:]:
        item = ablation.get(label)
        if not isinstance(item, dict) or item.get("explanation") is None:
            raise ValueError(f"Missing {label} explanation for id={main_row.get('id')}")
        candidates[label] = str(item["explanation"])

    scores = judge.score_explanations(
        str(main_row.get("question", "")),
        candidates,
        main_row.get("gold_answer"),
        main_row.get("gold_reasoning"),
    )
    main_scores = {label: deepcopy(scores[label]) for label in MAIN_LABELS}
    ablation_scores = {label: deepcopy(scores[label]) for label in ABLATION_LABELS[1:]}
    complete_score = deepcopy(scores["R_star_final"])
    complete_score["label"] = "Rstar_complete"
    ablation_scores["Rstar_complete"] = complete_score

    return {
        "id": main_row.get("id"),
        "dataset": main_row.get("dataset"),
        "execution": {"success": True},
        "statistics_eligible": True,
        "main_explanation_eval": main_scores,
        "ablation_explanation_eval": ablation_scores,
        "unified_explanation_eval": scores,
        "candidate_count": len(candidates),
        "rstar_complete_reused_from": "R_star_final",
    }

import json
import re

from src.datasets.gold_predicates import build_p_gold_from_raw
from src.evaluation.ablation import generate_ablation_explanations
from src.evaluation.ablation_coverage import (
    ablation_coverage_row,
    render_ablation_coverage_tables,
    summarize_ablation_coverage_rows,
)
from src.evaluation.gold_coverage import GoldCoverageJudge
from src.evaluation.unified_judge import ABLATION_LABELS
from src.llm.prompts import PromptLibrary
from src.predicates.predicate import Predicate


class RecordingBackTranslator:
    def __init__(self) -> None:
        self.direct_calls = []
        self.planned_calls = []

    def generate_without_predicates(self, question, R_A, R_B, R_C, runtime_answer=""):
        self.direct_calls.append((question, R_A, R_B, R_C, runtime_answer))
        return {"final_explanation": "direct no-Pess explanation", "evidence_plan": None}

    def generate(self, question, predicates, R_A="", R_B="", R_C="", runtime_answer=""):
        ids = [predicate.id for predicate in predicates]
        self.planned_calls.append((ids, R_A, R_B, R_C, runtime_answer))
        return "planned:" + ",".join(ids)


class CoverageLLM:
    mock = False

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        predicate_ids = sorted(set(re.findall(r"(?m)^- (g\d{4});", prompt)))
        labels = sorted(set(re.findall(r"Explanation \d+", prompt)))
        return json.dumps({"coverage": {predicate_id: labels for predicate_id in predicate_ids}})


class FailingImportanceAnnotator:
    def evaluate(self, question, gold_predicates):
        raise AssertionError("Persisted importance weights should be reused.")


def test_ablation_uses_single_pass_without_pess_and_raw_predicates_for_replacement() -> None:
    translator = RecordingBackTranslator()
    p_ess = [Predicate("e0001", "fact", "essential", "semantic")]
    p_raw = [Predicate("p0001", "assign", "raw", "ast")]

    outputs = generate_ablation_explanations(
        translator,
        "Task",
        p_ess,
        p_raw,
        "RA",
        "RB",
        "RC",
        "complete",
        runtime_answer="answer-a",
    )

    assert outputs["minus_P_ess"]["generation_mode"] == "single_pass_final_without_evidence_plan"
    assert outputs["minus_P_ess"]["explanation"] == "direct no-Pess explanation"
    assert translator.direct_calls == [("Task", "RA", "RB", "RC", "answer-a")]
    assert outputs["P_raw_instead_of_P_ess"]["included_sources"][0] == "P_raw"
    assert outputs["P_raw_instead_of_P_ess"]["explanation"] == "planned:p0001"
    assert any(ids == ["p0001"] for ids, _, _, _, runtime_answer in translator.planned_calls if runtime_answer == "answer-a")
    assert outputs["P_ess_only"]["explanation"] == "planned:e0001"


def test_ablation_coverage_reuses_weights_and_reports_complete_deltas() -> None:
    p_gold = build_p_gold_from_raw(
        "unit",
        [
            {"type": "gold_proof_premise", "metadata": {"source_text": "fact"}},
            {"type": "gold_proof_inference", "metadata": {"conclusion_text": "answer", "step_index": 1}},
        ],
        "answer",
    )
    main_row = {
        "id": "x",
        "dataset": "unit",
        "question": "Task",
        "P_gold": p_gold,
        "gold_coverage": {
            "P_gold_importance": {
                "status": "ok",
                "weights": {"g0001": 1, "g0002": 3},
                "annotator_input": "task_and_dataset_gold_predicates_only",
                "errors": [],
            }
        },
    }
    ablation = {
        label: {"explanation": f"{label} explanation"}
        for label in ABLATION_LABELS
    }
    row = ablation_coverage_row(
        main_row,
        ablation,
        GoldCoverageJudge(
            CoverageLLM(),
            PromptLibrary("configs/prompts.yaml"),
            {"randomize_order": True, "random_order_repeats": 1},
        ),
        FailingImportanceAnnotator(),
    )
    summary = summarize_ablation_coverage_rows(
        [row],
        {"bootstrap_samples": 100, "permutation_samples": 100},
    )
    table = render_ablation_coverage_tables(summary)

    assert set(row["candidate_coverage"]) == set(ABLATION_LABELS)
    assert row["P_gold_importance"]["weights"] == {"g0001": 1, "g0002": 3}
    assert summary["candidate_summaries"]["Rstar_complete"]["num_weighted_evaluated"] == 1
    assert summary["comparisons"]["weighted_gold_coverage"]["minus_P_ess"]["n"] == 1
    assert "Rstar_complete - P_raw_instead_of_P_ess" in table

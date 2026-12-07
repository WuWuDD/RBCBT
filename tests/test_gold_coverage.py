import json
import re

from src.datasets.gold_predicates import build_p_gold_from_raw, canonical_gold_predicates
from src.evaluation.gold_coverage import (
    GoldCoverageJudge,
    GoldPredicateImportanceAnnotator,
    coverage_row,
    render_gold_coverage_tables,
    summarize_gold_coverage_rows,
)
from src.llm.prompts import PromptLibrary


class CoverageLLM:
    mock = False

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        predicate_ids = sorted(set(re.findall(r"(?m)^- (g\d{4});", prompt)))
        labels = sorted(set(re.findall(r"Explanation \d+", prompt)))
        return json.dumps(
            {
                "coverage": {
                    predicate_id: labels if index == 0 else labels[:1]
                    for index, predicate_id in enumerate(predicate_ids)
                }
            }
        )


class EmptyThenValidCoverageLLM(CoverageLLM):
    def __init__(self) -> None:
        self.calls = 0
        self.invalidations = 0

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        self.calls += 1
        if self.calls == 1:
            return ""
        return super().generate(prompt, temperature=temperature, max_tokens=max_tokens)

    def invalidate_cache(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> None:
        self.invalidations += 1


class InvalidCoverageLLM:
    mock = False

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        self.calls += 1
        return json.dumps({"coverage": {}})


class ImportanceLLM:
    mock = False

    def __init__(self) -> None:
        self.prompt = ""

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        self.prompt = prompt
        predicate_ids = re.findall(r"(?m)^- id=(g\d+);", prompt)
        return json.dumps({"weights": {predicate_id: index + 1 for index, predicate_id in enumerate(predicate_ids)}})

    def invalidate_cache(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> None:
        return None


def test_entailmentbank_canonicalization_resolves_intermediate_references() -> None:
    raw = [
        {
            "type": "gold_proof_premise",
            "metadata": {"source_text": "plants need sunlight", "step_index": 1},
        },
        {
            "type": "gold_proof_inference",
            "metadata": {"conclusion_id": "int1", "conclusion_text": "plants use sunlight", "step_index": 1},
        },
        {
            "type": "gold_proof_premise",
            "metadata": {"source_text": "int1", "step_index": 2},
        },
        {
            "type": "gold_proof_inference",
            "metadata": {"conclusion_id": "hypothesis", "conclusion_text": "plants grow", "step_index": 2},
        },
    ]
    predicates = canonical_gold_predicates("entailmentbank", raw)
    assert [item["text"] for item in predicates] == ["plants need sunlight", "plants use sunlight", "plants grow"]
    assert [item["kind"] for item in predicates] == ["premise", "inference", "inference"]


def test_coverage_judge_is_anonymous_and_returns_predicate_sets() -> None:
    judge = GoldCoverageJudge(
        CoverageLLM(),
        PromptLibrary("configs/prompts.yaml"),
        {"randomize_order": True, "random_order_repeats": 1, "random_order_seed": 2026},
    )
    result = judge.evaluate(
        "Task",
        [
            {"id": "g0001", "kind": "premise", "text": "fact", "is_final_answer": False, "metadata": {}},
            {"id": "g0002", "kind": "inference", "text": "conclusion", "is_final_answer": False, "metadata": {}},
        ],
        {"R_A_direct": "fact", "R_star_final": "fact and conclusion"},
    )
    scores = result["candidate_coverage"]
    assert scores["R_A_direct"]["covered_count"] >= 1
    assert scores["R_star_final"]["gold_predicate_count"] == 2
    assert result["judge_order_mode"] == "randomized_majority"
    assert all("R_" not in label for mapping in result["anonymous_orders"] for label in mapping)


def test_coverage_retries_empty_response_and_uses_only_valid_pass() -> None:
    llm = EmptyThenValidCoverageLLM()
    judge = GoldCoverageJudge(
        llm,
        PromptLibrary("configs/prompts.yaml"),
        {
            "random_order_repeats": 1,
            "max_tokens": 4096,
            "max_retries": 1,
            "require_all_passes": True,
        },
    )
    result = judge.evaluate(
        "Task",
        [{"id": "g0001", "content": "fact", "metadata": {"p_gold_kind": "premise"}}],
        {"R_A_direct": "fact", "R_star_final": "fact"},
    )
    assert result["evaluation_status"] == "ok"
    assert result["judge_passes"] == 1
    assert result["judge_passes_failed"] == 0
    assert result["candidate_coverage"]["R_star_final"]["evaluation_valid"] is True
    assert llm.calls == 2
    assert llm.invalidations == 1


def test_invalid_coverage_is_excluded_from_summary() -> None:
    llm = InvalidCoverageLLM()
    judge = GoldCoverageJudge(
        llm,
        PromptLibrary("configs/prompts.yaml"),
        {
            "random_order_repeats": 1,
            "max_retries": 1,
            "require_all_passes": True,
        },
    )
    result = judge.evaluate(
        "Task",
        [{"id": "g0001", "content": "fact", "metadata": {"p_gold_kind": "premise"}}],
        {"R_A_direct": "fact", "R_star_final": "fact"},
    )
    summary = summarize_gold_coverage_rows([result], {"bootstrap_samples": 100, "permutation_samples": 100})
    assert result["evaluation_status"] == "invalid"
    assert result["candidate_coverage"]["R_star_final"]["gold_coverage"] is None
    assert result["candidate_coverage"]["R_star_final"]["evaluation_valid"] is False
    assert result["judge_passes"] == 0
    assert result["judge_passes_failed"] == 1
    assert llm.calls == 2
    assert summary["num_invalid_rows"] == 1
    assert summary["candidate_summaries"]["R_star_final"]["num_evaluated"] == 0
    assert summary["candidate_summaries"]["R_star_final"]["num_invalid"] == 1
    assert summary["comparison"]["R_star_final_minus_R_A_direct"]["n"] == 0


def test_coverage_summary_and_table() -> None:
    row = coverage_row(
        {
            "id": "x",
            "dataset": "unit",
            "question": "Task",
            "gold_answer": "yes",
            "P_gold": build_p_gold_from_raw("unit", [
                {"type": "gold_proof_premise", "metadata": {"source_text": "fact"}},
                {"type": "gold_proof_inference", "metadata": {"conclusion_text": "derived", "step_index": 1}},
                {"type": "gold_proof_inference", "metadata": {"conclusion_text": "answer", "step_index": 2}},
            ], "yes"),
            "R_A": "fact",
            "R_star": "fact and derived",
        },
        GoldCoverageJudge(CoverageLLM(), PromptLibrary("configs/prompts.yaml"), {"random_order_repeats": 1}),
    )
    summary = summarize_gold_coverage_rows([row], {"bootstrap_samples": 100, "permutation_samples": 100})
    table = render_gold_coverage_tables(summary)
    assert summary["candidate_summaries"]["R_star_final"]["num_evaluated"] == 1
    assert "R_star_final - R_A_direct" in table


def test_weighted_coverage_uses_blinded_gold_only_importance_annotation() -> None:
    p_gold = build_p_gold_from_raw("unit", [
        {"type": "gold_proof_premise", "metadata": {"source_text": "fact"}},
        {"type": "gold_proof_inference", "metadata": {"conclusion_text": "derived", "step_index": 1}},
        {"type": "gold_proof_inference", "metadata": {"conclusion_text": "answer", "step_index": 2}},
    ], "yes")
    importance_llm = ImportanceLLM()
    row = coverage_row(
        {
            "id": "weighted",
            "dataset": "unit",
            "question": "Task",
            "P_gold": p_gold,
            "R_A": "direct explanation marker",
            "R_star": "final explanation marker",
        },
        GoldCoverageJudge(CoverageLLM(), PromptLibrary("configs/prompts.yaml"), {"randomize_order": False, "random_order_repeats": 1}),
        importance_annotator=GoldPredicateImportanceAnnotator(
            importance_llm,
            PromptLibrary("configs/prompts.yaml"),
            {"importance_weights": {"enabled": True, "max_tokens": 128}},
        ),
    )
    ra = row["candidate_coverage"]["R_A_direct"]
    rstar = row["candidate_coverage"]["R_star_final"]
    assert row["P_gold_importance"]["weights"] == {"g0001": 1, "g0002": 2, "g0003": 3}
    assert ra["weighted_gold_coverage"] == 100.0
    assert rstar["weighted_gold_coverage"] == 100.0 / 6.0
    assert ra["critical_predicate_recall"] == 100.0
    assert rstar["critical_predicate_recall"] == 0.0
    assert "direct explanation marker" not in importance_llm.prompt
    assert "final explanation marker" not in importance_llm.prompt
    summary = summarize_gold_coverage_rows([row], {"bootstrap_samples": 100, "permutation_samples": 100})
    assert summary["candidate_summaries"]["R_A_direct"]["mean_weighted_gold_coverage"] == 100.0
    assert summary["weighted_comparison"]["R_star_final_minus_R_A_direct"]["n"] == 1


def test_generic_canonicalization_removes_derived_premise_and_rejects_llm_gold() -> None:
    raw = [
        {
            "type": "gold_proof_premise",
            "metadata": {"source_text": "fact", "step_id": "D1", "parent_kind": "original_premise"},
        },
        {
            "type": "gold_proof_inference",
            "metadata": {"conclusion_text": "intermediate", "step_id": "D1"},
        },
        {
            "type": "gold_proof_premise",
            "metadata": {
                "source_text": "intermediate",
                "step_id": "D2",
                "parent_kind": "derived_step",
                "parent_reference": "D1",
            },
        },
        {
            "type": "gold_proof_inference",
            "metadata": {"conclusion_text": "final", "step_id": "D2"},
        },
    ]
    predicates = canonical_gold_predicates("pfolio", raw)
    assert [item["text"] for item in predicates] == ["fact", "intermediate", "final"]

    legacy_llm = [
        {
            "type": "gold_reasoning_step",
            "content": "model claim",
            "metadata": {"derived_from": "llm_gold_reasoning_normalization"},
        }
    ]
    assert [item["text"] for item in canonical_gold_predicates("proofwriter", legacy_llm, gold_answer="True")] == ["True"]

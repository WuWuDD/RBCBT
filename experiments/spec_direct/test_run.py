import json
from pathlib import Path

import pytest

from experiments.spec_direct.run import (
    DIMENSIONS,
    answer_decision,
    generate_rows,
    load_source,
    paired_summary,
    strict_paired_judge,
    summarize,
)
from src.llm.prompts import PromptLibrary
from src.utils.io import write_jsonl


class FakeLLM:
    model = "test-model"
    base_url = "https://test.invalid/v1"
    default_max_tokens = 256

    def __init__(self, response="An explanation."):
        self.response = response
        self.prompts = []

    def set_request_context(self, **context):
        pass

    def generate(self, prompt, temperature=0.0):
        self.prompts.append(prompt)
        return self.response

    def invalidate_cache(self, prompt, temperature=0.0):
        pass


def example_row():
    return {
        "id": "eb-1", "statistics_eligible": True,
        "question": "What follows from the evidence?",
        "code_reasoning_spec": {
            "target": "result", "proposed_answer": "Answer A",
            "ordered_steps": [{"step_id": "s1", "role": "premise", "claim": "Fact A", "depends_on_steps": []}],
            "answer_support_steps": ["s1"],
        },
        "generated_code": "SECRET_CODE", "execution": {"answer": "SECRET_PROGRAM_ANSWER"},
        "gold_answer": "SECRET_GOLD_ANSWER", "gold_reasoning": ["SECRET_GOLD_PROOF"],
        "R_B": "SECRET_RB", "R_C": "SECRET_RC", "R_star": "Frozen explanation.",
        "P_gold": [{"id": "g1", "content": "Fact A", "kind": "premise"}],
    }


def test_generation_has_no_code_or_gold_leakage(tmp_path):
    llm = FakeLLM("Fact A therefore Answer A.")
    prompt_path = Path(__file__).parent / "prompts.yaml"
    output = generate_rows([example_row()], llm, PromptLibrary(prompt_path), 0.0,
                           tmp_path / "generation.jsonl", resume=False)
    assert output[0]["status"] == "complete"
    assert output[0]["proposed_answer"] == "Answer A"
    assert "Fact A" in llm.prompts[0]
    for secret in ("SECRET_CODE", "SECRET_PROGRAM_ANSWER", "SECRET_GOLD_ANSWER",
                   "SECRET_GOLD_PROOF", "SECRET_RB", "SECRET_RC", "Frozen explanation"):
        assert secret not in llm.prompts[0]


def test_source_loader_requires_saved_weight_annotation(tmp_path):
    source = tmp_path / "main_results.jsonl"
    coverage = tmp_path / "gold_coverage.jsonl"
    write_jsonl(source, [example_row()])
    write_jsonl(coverage, [{"id": "eb-1", "P_gold_importance": {"status": "ok", "weights": {"g1": 3}}}])
    rows, annotations = load_source({"source_results": str(source), "source_coverage": str(coverage)}, 1)
    assert rows[0]["id"] == "eb-1"
    assert annotations["eb-1"]["P_gold_importance"]["weights"]["g1"] == 3
    with pytest.raises(ValueError, match="Expected 2 eligible rows"):
        load_source({"source_results": str(source), "source_coverage": str(coverage)}, 2)


def test_judge_rejects_missing_scores_instead_of_defaulting():
    llm = FakeLLM(json.dumps({"scores": {"Explanation 1": {"clarity": 90}}}))
    prompts = PromptLibrary(Path(__file__).parent / "evaluation_prompts.yaml")
    with pytest.raises(RuntimeError, match="Judge pass 0 failed"):
        strict_paired_judge("Task", {"R_star_frozen": "One", "Spec_direct": "Two"},
                            llm, prompts, {"parse_retries": 0}, "eb-1")


def test_judge_anonymizes_and_averages_four_scores():
    payload = {"scores": {
        "Explanation 1": {"clarity": 90, "completeness": 80, "coherence": 70, "faithfulness": 60},
        "Explanation 2": {"clarity": 80, "completeness": 80, "coherence": 80, "faithfulness": 80},
    }}
    llm = FakeLLM(json.dumps(payload))
    prompts = PromptLibrary(Path(__file__).parent / "evaluation_prompts.yaml")
    result = strict_paired_judge("Task", {"R_star_frozen": "One", "Spec_direct": "Two"},
                                 llm, prompts, {"parse_retries": 0}, "eb-1")
    assert {item["overall"] for item in result["scores"].values()} == {75.0, 80.0}
    assert "R_star_frozen" not in llm.prompts[0]
    assert "Spec_direct" not in llm.prompts[0]


def test_summary_excludes_incomplete_pairs():
    row = example_row()
    summary, details = summarize([row], [{"id": "eb-1", "status": "failed"}], [], [],
                                 {"bootstrap_samples": 100, "permutation_samples": 100})
    assert summary["selection"]["paired_complete"] == 0
    assert details[0]["paired_complete"] is False
    assert paired_summary([1.0, 2.0], 100, 100, 2026)["n"] == 2


def test_summary_preserves_paired_delta_and_answer_source():
    row = example_row()
    row["gold_answer"] = "Answer A"
    row["execution"]["answer"] = "Answer A"
    row["R_star"] = "Fact A leads to Answer A."
    generation = [{"id": "eb-1", "status": "complete", "explanation": "Fact A, so Answer A."}]
    judged = [{"id": "eb-1", "status": "complete", "scores": {
        "R_star_frozen": {dim: 90 for dim in (*DIMENSIONS, "overall")},
        "Spec_direct": {dim: 85 for dim in (*DIMENSIONS, "overall")},
    }}]
    covered = [{"id": "eb-1", "status": "complete", "candidate_coverage": {
        "R_star_frozen": {"gold_coverage": 100, "weighted_gold_coverage": 100,
                          "critical_predicate_recall": 100},
        "Spec_direct": {"gold_coverage": 50, "weighted_gold_coverage": 50,
                        "critical_predicate_recall": 50},
    }}]
    summary, details = summarize([row], generation, judged, covered,
                                 {"bootstrap_samples": 100, "permutation_samples": 100})
    assert summary["selection"]["paired_complete"] == 1
    assert summary["metrics"]["overall"]["R_star_minus_spec"]["mean_delta"] == 5
    assert summary["metrics"]["weighted_gold_coverage"]["R_star_minus_spec"]["mean_delta"] == 50
    assert details[0]["proposed_equals_program_normalized"] is True


@pytest.mark.parametrize(
    ("kind", "text", "target", "expected"),
    [
        ("musique", "It is Holme Fen, Cambridgeshire.", "Holme Fen, Cambridgeshire", True),
        ("hover", "Evidence supports one part, but the final verdict is Not Supported.", "Not Supported", True),
        ("hover", "The final verdict is Not Supported.", "Supported", False),
        ("proofwriter", "The final verdict is False.", "False", True),
        ("proofwriter", "The final verdict is False.", "True", False),
    ],
)
def test_dataset_specific_answer_diagnostic(kind, text, target, expected):
    assert answer_decision(text, target, kind, explanation=True).correct is expected
    if kind == "proofwriter":
        assert answer_decision(False, target, kind).correct is (target == "False")

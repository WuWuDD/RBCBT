import pytest

from src.codegen.executor import execute_code
from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.main import build_components, load_config
from src.predicates.ast_extractor import ASTPredicateExtractor
from src.predicates.distiller import (
    PredicateDistillationError,
    _llm_semantic_distill_once,
    distill_predicates,
)
from src.predicates.runtime_extractor import extract_execution_predicates
from src.predicates.set_level_optimizer import (
    CandidateSet,
    _parse_evaluations,
    _passes_substantive_grounding_gate,
    _selection_gate,
)


def _raw_predicates(code: str):
    execution = execute_code(code)
    assert execution.success
    ast_predicates = ASTPredicateExtractor().extract(code)
    runtime_predicates = extract_execution_predicates(
        execution.trace,
        start_index=len(ast_predicates),
    )
    return execution, ast_predicates + runtime_predicates


def test_set_level_best_of_k_runs_complete_mock_protocol(tmp_path) -> None:
    code = "premise = True\nbridge = premise\nanswer = bridge\n"
    execution, raw = _raw_predicates(code)
    llm = LLMClient(mock=True, cache_dir=tmp_path / "cache")
    prompts = PromptLibrary(
        "configs/prompts.yaml",
        overlay_paths=["configs/prompts_pess_set_level.yaml"],
    )
    artifacts = {}

    distilled = distill_predicates(
        raw,
        execution,
        code=code,
        question="What follows from the premise?",
        llm=llm,
        prompts=prompts,
        strategy="set_level_best_of_k",
        strategy_config={
            "evaluator_repeats": 3,
            "evaluator_seed": 2026,
        },
        artifacts=artifacts,
    )

    assert artifacts["status"] == "complete"
    assert artifacts["strategy"] == "set_level_best_of_k"
    assert artifacts["selection_gate_protocol"] == "required_diagnostics_v1"
    assert len(artifacts["candidates"]) == 5
    assert len(artifacts["screening_evaluations"]) == 3
    assert len(artifacts["refinement_input_candidate_ids"]) == 2
    assert set(artifacts["final_evaluation"]["scores"]) == {"c0", "c1", "c2", "c3", "c4"}
    assert artifacts["selected_candidate_id"] in {"c0", "c1", "c2", "c3", "c4"}
    assert artifacts["final_selection_gate"]["selected_tier"] == "fully_grounded"
    assert any(predicate.type == "answer" for predicate in distilled)

    allowed_ids = {
        source_id
        for candidate in artifacts["candidates"]
        for source_id in candidate["selected_source_ids"] + candidate["omitted_source_ids"]
    }
    for predicate in distilled:
        assert set(predicate.metadata["provenance_ids"]) <= allowed_ids


def test_default_distillation_strategy_remains_one_shot(tmp_path) -> None:
    code = "premise = True\nanswer = premise\n"
    execution, raw = _raw_predicates(code)
    llm = LLMClient(mock=True, cache_dir=tmp_path / "cache")
    prompts = PromptLibrary("configs/prompts.yaml")
    artifacts = {}

    distilled = distill_predicates(
        raw,
        execution,
        code=code,
        question="What follows?",
        llm=llm,
        prompts=prompts,
        artifacts=artifacts,
    )

    assert distilled
    assert artifacts == {}


def test_set_evaluator_rejects_missing_candidate() -> None:
    with pytest.raises(PredicateDistillationError, match="omitted candidates"):
        _parse_evaluations(
            {
                "evaluations": [
                    {
                        "candidate_id": "c0",
                        "importance": 80,
                        "sufficiency": 80,
                        "connectivity": 80,
                        "non_redundancy": 80,
                        "conciseness": 80,
                        "missing_bridge_source_ids": [],
                        "unsupported_claims": [],
                        "redundant_groups": [],
                        "task_conflict": False,
                        "critique": "valid",
                    }
                ]
            },
            {"c0", "c1"},
            {
                "importance": 0.2,
                "sufficiency": 0.25,
                "connectivity": 0.25,
                "non_redundancy": 0.15,
                "conciseness": 0.15,
            },
        )


def test_unknown_distillation_strategy_is_rejected() -> None:
    code = "answer = True\n"
    execution, raw = _raw_predicates(code)

    with pytest.raises(PredicateDistillationError, match="Unknown predicate distillation strategy"):
        distill_predicates(raw, execution, code=code, strategy="unknown")


def test_set_level_config_overlays_only_predicate_prompts(tmp_path) -> None:
    config = load_config("configs/5.6luna_set_level_pess_juai.yaml")
    config["mock_llm"] = True
    config["llm"]["cache_dir"] = str(tmp_path / "cache")

    components = build_components(config)

    assert "predicate_set_evaluator" not in components["prompts"].templates
    assert "predicate_set_evaluator" in components["predicate_prompts"].templates
    assert components["prompts"].templates["code_generation"] == components["predicate_prompts"].templates["code_generation"]
    assert components["predicate_prompts"].overlay_paths[0].as_posix() == "configs/prompts_pess_set_level.yaml"


class _StaticInvalidSourceLLM:
    def generate(self, _prompt: str) -> str:
        return (
            '{"semantic_predicates": [{"claim": "answer", "role": "answer", '
            '"source_ids": ["p0001", "invented"], "depends_on_source_ids": []}], '
            '"omitted_source_ids": []}'
        )


def test_set_level_strict_source_constraint_rejects_unknown_ids() -> None:
    code = "answer = True\n"
    _, raw = _raw_predicates(code)

    with pytest.raises(PredicateDistillationError, match="outside P_raw"):
        _llm_semantic_distill_once(
            raw,
            "What follows?",
            _StaticInvalidSourceLLM(),
            PromptLibrary("configs/prompts.yaml"),
            request_prompt="strict candidate",
            strict_source_ids=True,
        )


def test_set_evaluator_preserves_structured_grounding_findings() -> None:
    scores = _parse_evaluations(
        {
            "evaluations": [
                {
                    "candidate_id": "Candidate 1",
                    "importance": 40,
                    "sufficiency": 35,
                    "connectivity": 30,
                    "non_redundancy": 90,
                    "conciseness": 90,
                    "missing_bridge_source_ids": ["p0002"],
                    "unsupported_claims": ["e0001"],
                    "redundant_groups": [],
                    "task_conflict": True,
                    "critique": "The answer path changes entities.",
                }
            ]
        },
        {"Candidate 1"},
        {
            "importance": 0.2,
            "sufficiency": 0.3,
            "connectivity": 0.3,
            "non_redundancy": 0.1,
            "conciseness": 0.1,
        },
        source_ids={"p0001", "p0002"},
        candidate_predicate_ids={"Candidate 1": {"e0001"}},
    )

    result = scores["Candidate 1"]
    assert result["task_conflict"] is True
    assert result["missing_bridge_source_ids"] == ["p0002"]
    assert result["unsupported_claims"] == ["e0001"]
    assert not _passes_substantive_grounding_gate(result)


def test_set_evaluator_requires_all_gate_diagnostics() -> None:
    with pytest.raises(PredicateDistillationError, match="missing_bridge_source_ids"):
        _parse_evaluations(
            {
                "evaluations": [
                    {
                        "candidate_id": "Candidate 1",
                        "importance": 80,
                        "sufficiency": 80,
                        "connectivity": 80,
                        "non_redundancy": 80,
                        "conciseness": 80,
                        "critique": "diagnostics omitted",
                    }
                ]
            },
            {"Candidate 1"},
            {
                "importance": 0.2,
                "sufficiency": 0.25,
                "connectivity": 0.25,
                "non_redundancy": 0.15,
                "conciseness": 0.15,
            },
            source_ids={"p0001"},
            candidate_predicate_ids={"Candidate 1": {"e0001"}},
        )


def test_set_evaluator_rejects_unknown_gate_ids() -> None:
    with pytest.raises(PredicateDistillationError, match="unknown missing bridge source ids"):
        _parse_evaluations(
            {
                "evaluations": [
                    {
                        "candidate_id": "Candidate 1",
                        "importance": 80,
                        "sufficiency": 80,
                        "connectivity": 80,
                        "non_redundancy": 80,
                        "conciseness": 80,
                        "missing_bridge_source_ids": ["invented"],
                        "unsupported_claims": [],
                        "redundant_groups": [],
                        "task_conflict": False,
                        "critique": "invalid source id",
                    }
                ]
            },
            {"Candidate 1"},
            {
                "importance": 0.2,
                "sufficiency": 0.25,
                "connectivity": 0.25,
                "non_redundancy": 0.15,
                "conciseness": 0.15,
            },
            source_ids={"p0001"},
            candidate_predicate_ids={"Candidate 1": {"e0001"}},
        )


def test_selection_gate_excludes_higher_utility_conflicting_candidate() -> None:
    candidates = [
        CandidateSet("c0", "high_but_conflicting", []),
        CandidateSet("c1", "lower_but_grounded", []),
    ]
    evaluations = {
        "c0": {
            "utility": 99,
            "task_conflict": True,
            "missing_bridge_source_ids": [],
            "unsupported_claims": [],
        },
        "c1": {
            "utility": 80,
            "task_conflict": False,
            "missing_bridge_source_ids": [],
            "unsupported_claims": [],
        },
    }

    pool, tier, grounded, conflict_free = _selection_gate(candidates, evaluations)

    assert tier == "fully_grounded"
    assert [candidate.candidate_id for candidate in pool] == ["c1"]
    assert [candidate.candidate_id for candidate in grounded] == ["c1"]
    assert [candidate.candidate_id for candidate in conflict_free] == ["c1"]


def test_selection_gate_uses_conflict_free_fallback_for_missing_bridge() -> None:
    candidates = [CandidateSet("c0", "incomplete", [])]
    evaluations = {
        "c0": {
            "task_conflict": False,
            "missing_bridge_source_ids": ["p0002"],
            "unsupported_claims": [],
        }
    }

    pool, tier, grounded, conflict_free = _selection_gate(candidates, evaluations)

    assert tier == "conflict_free"
    assert pool == conflict_free == candidates
    assert grounded == []

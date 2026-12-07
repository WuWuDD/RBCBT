from src.datasets.base import DatasetInstance
from src.datasets.gold_predicates import build_p_gold
from src.evaluation.eligibility import is_statistics_eligible
from src.main import build_components, load_config, run_instance


def test_full_pipeline_mock_dataset_instance(tmp_path) -> None:
    config = load_config("configs/5.4mini.yaml")
    config["mock_llm"] = True
    config["skip_ablation"] = True
    config["llm"]["cache_dir"] = str(tmp_path / "cache")
    instance = DatasetInstance(
        id="unit_001",
        dataset="unit",
        question="If Alice has 3 apples and buys 2 more, how many apples does she have?",
        gold_answer="5",
        gold_reasoning=["Alice starts with 3 apples.", "Alice buys 2 more apples.", "3 + 2 = 5."],
        gold_predicates=[
            {"type": "operation", "content": "add(3, 2, 5)"},
            {"type": "answer", "content": "answer(5)"},
        ],
        metadata={"mock_code": "initial = 3\nadded = 2\ntotal = initial + added\nanswer = total"},
    )
    instance.gold_predicates = build_p_gold(instance)
    result = run_instance(instance, config, build_components(config))
    assert result["execution"]["success"]
    assert result["execution"]["answer"] == 5
    assert result["ast_predicates"]
    assert result["execution_predicates"]
    assert result["raw_predicates"]
    assert result["essential_predicates"]
    assert set(result["predicate_eval"]) == {"P_raw", "P_ess"}
    assert "P_gold" in result
    assert "gold_predicates_used" not in result
    assert all(predicate["metadata"]["p_gold_schema"] == "dataset_canonical_v1" for predicate in result["P_gold"])
    assert "R_C_ast" in result["explanation_eval"]
    assert result["R_star"]
    assert result["R_star_artifacts"]["evidence_plan"]
    assert result["R_star_artifacts"]["final"]
    assert "draft" not in result["R_star_artifacts"]
    assert "critique" not in result["R_star_artifacts"]
    assert result["R_star_artifacts"]["final_explanation"] == result["R_star"]
    coverage = result["gold_coverage"]["candidate_coverage"]
    assert coverage["R_A_direct"]["word_count"] > 0
    assert coverage["R_B_code"]["word_count"] > 0
    assert coverage["R_C_ast"]["word_count"] > 0
    assert coverage["R_star_final"]["word_count"] > 0


def test_execution_failure_skips_generation_and_evaluation() -> None:
    config = load_config("configs/5.4mini.yaml")
    config["mock_llm"] = True
    config["skip_ablation"] = False
    instance = DatasetInstance(
        id="unit_failed",
        dataset="unit",
        question="What follows?",
        gold_answer="yes",
        gold_reasoning=["A fact."],
        gold_predicates=[{"type": "answer", "content": "answer(yes)"}],
        metadata={"mock_code": "answer = undefined_reasoning_step"},
    )
    instance.gold_predicates = build_p_gold(instance)

    result = run_instance(instance, config, build_components(config))

    assert result["execution"]["success"] is False
    assert result["statistics_eligible"] is False
    assert result["skip_reason"] == "code_execution_failed"
    assert result["generated_code"] is None
    assert result["skip_error"] is None
    assert result["trace"] is None
    assert result["execution"]["error"] is None
    assert result["execution"]["stderr"] is None
    assert result["execution"]["trace"] is None
    for field in ("R_A", "R_B", "R_C", "R_star", "R_star_artifacts"):
        assert result[field] is None
    assert result["predicate_eval"] is None
    assert result["explanation_eval"] is None


def test_failed_execution_cannot_be_forced_into_statistics() -> None:
    row = {
        "statistics_eligible": True,
        "execution": {"success": False, "answer": None},
    }

    assert is_statistics_eligible(row) is False


def test_entailmentbank_boolean_code_answer_is_excluded() -> None:
    config = load_config("configs/5.4mini.yaml")
    config["mock_llm"] = True
    config["skip_ablation"] = True
    instance = DatasetInstance(
        id="unit_boolean_answer",
        dataset="entailmentbank",
        question="What substance is produced?",
        gold_answer="oxygen",
        gold_reasoning=["Plants produce oxygen."],
        gold_predicates=[{"type": "answer", "content": "answer(oxygen)"}],
        metadata={"mock_code": "premise = True\nanswer = premise"},
    )
    instance.gold_predicates = build_p_gold(instance)

    result = run_instance(instance, config, build_components(config))

    assert result["execution"]["success"] is True
    assert result["statistics_eligible"] is False
    assert result["skip_reason"] == "code_answer_shape_failed"
    assert result["R_star"] is None


def test_pfolio_uses_its_own_prompt_file() -> None:
    config = load_config("configs/5.4mini.yaml")
    config["dataset"] = "pfolio_hard"
    components = build_components(config)

    assert components["prompts"].path.as_posix() == "configs/prompt_pfo.yaml"
    assert "open-world first-order logical inference" in components["prompts"].templates["code_reasoning_spec"]


def test_boardgameqa_uses_its_own_prompt_file() -> None:
    config = load_config("configs/5.4mini.yaml")
    config["dataset"] = "boardgameqa_depth4_hard"
    components = build_components(config)

    assert components["prompts"].path.as_posix() == "configs/prompt_boardgameqa.yaml"
    assert all("boardgame" not in template.lower() for template in components["prompts"].templates.values())
    assert "signed literals" in components["prompts"].templates["code_reasoning_spec"]
    assert "Not established" in components["prompts"].templates["code_reasoning_spec"]
    assert "explicit opposite" in components["prompts"].templates["llm_judge"]
    assert "does not cover" in components["prompts"].templates["gold_predicate_coverage"]


def test_explicit_prompt_path_overrides_dataset_default() -> None:
    config = load_config("configs/5.4mini.yaml")
    config["dataset"] = "pfolio_hard"
    config["prompt_path"] = "configs/prompts.yaml"

    components = build_components(config)

    assert components["prompts"].path.as_posix() == "configs/prompts.yaml"

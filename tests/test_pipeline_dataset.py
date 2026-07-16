from src.datasets.base import DatasetInstance
from src.datasets.gold_predicates import build_p_gold
from src.main import build_components, load_config, run_instance


def test_full_pipeline_mock_dataset_instance() -> None:
    config = load_config("configs/5.4mini.yaml")
    config["mock_llm"] = True
    config["skip_ablation"] = True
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

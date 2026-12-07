import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml

from experiments.weight_sensitivity.core import (
    DIMENSIONS, aggregate, choose, evaluate, grid_weights, load_source, mean_ci,
    random_families, semantic_signature, simulate, source_jaccard, top_two,
    utility, validate_record, weight_schemes, weights,
)
from experiments.weight_sensitivity.run import main, score_diagnostics


BASE = (.20, .25, .25, .15, .15)


def predicate(key, source_ids, parents=None, content=None):
    return {"id": key, "type": "semantic_inference", "content": content or key,
            "depends_on": parents or [], "metadata": {"provenance_ids": source_ids}}


def fixture_row(name="instance-1"):
    universe = {"p1", "p2", "p3"}
    sets = [
        ("c0", "balanced_one_shot", [predicate("e1", ["p1", "p2"])], [90, 90, 90, 70, 70]),
        ("c1", "bridge", [predicate("e1", ["p1"]), predicate("e2", ["p3"], ["e1"])], [80, 80, 80, 95, 95]),
        ("c2", "set_level_refinement", [predicate("e1", ["p2"])], [85, 85, 85, 85, 85]),
    ]
    candidates, scores = [], {}
    for cid, perspective, predicates, values in sets:
        used = {s for p in predicates for s in p["metadata"]["provenance_ids"]}
        candidates.append({"candidate_id": cid, "perspective": perspective,
                           "predicate_count": len(predicates), "semantic_predicates": predicates,
                           "selected_source_ids": sorted(used), "omitted_source_ids": sorted(universe-used)})
        score = dict(zip(DIMENSIONS, values))
        score["utility"] = utility(score, BASE)
        scores[cid] = score
    return {"id": name, "statistics_eligible": True, "question": "A toy test task", "R_A": "a", "R_star": "b",
            "execution": {"success": True}, "raw_predicates": [{"id": key} for key in ("p1", "p2", "p3", "p4")],
            "essential_predicates": copy.deepcopy(candidates[2]["semantic_predicates"]),
            "predicate_distillation_artifacts": {
                "status": "complete", "strategy": "set_level_best_of_k", "weights": dict(zip(DIMENSIONS, BASE)),
                "source_predicate_count": 3, "candidates": candidates,
                "final_evaluation": {"candidate_order": ["c1", "c2", "c0"], "scores": scores},
                "screening_summary": {cid: scores[cid] for cid in ("c0", "c1")},
                "refinement_input_candidate_ids": ["c1", "c0"], "selected_candidate_id": "c2",
                "final_selection_gate": {"selection_pool_candidate_ids": ["c1", "c2", "c0"]},
            }}


@pytest.mark.parametrize("value", [
    [0, 0, 0, 0, 0], [-1, 1, 1, 1, 1], [True, 1, 1, 1, 1],
    [float("nan"), 1, 1, 1, 1], [float("inf"), 1, 1, 1, 1], [1, 2], {"importance": 1},
])
def test_rejects_invalid_weights(value):
    with pytest.raises(ValueError):
        weights(value)


def test_normalizes_weights_and_preserves_dimension_order():
    assert weights([1, 1, 1, 1, 1]) == (.2,)*5
    assert weights(dict(reversed(list(zip(DIMENSIONS, BASE))))) == BASE


def test_original_baseline_and_both_denominators():
    record = validate_record(fixture_row(), 1, BASE)
    result = evaluate(record, BASE)
    assert result["selected_candidate_id"] == "c2"
    assert result["source_jaccard"] == 1
    assert result["same_exact_semantic_graph"] is True
    assert result["size_ratio_full_raw"] == .25
    assert result["size_ratio_prepared"] == 1/3
    assert not result["screening_order_changed"]


def test_frozen_gate_excludes_high_utility_candidate():
    row = fixture_row()
    row["predicate_distillation_artifacts"]["final_selection_gate"]["selection_pool_candidate_ids"] = ["c2"]
    record = validate_record(row, 1, BASE)
    assert evaluate(record, weights([0, 0, 0, 0, 1]))["selected_candidate_id"] == "c2"


def test_exact_ties_preserve_saved_order_and_prefer_smaller_set():
    scores = {cid: {key: 90 for key in DIMENSIONS} for cid in ("x", "y")}
    candidates = {cid: {"predicate_count": 1} for cid in scores}
    assert choose(candidates, scores, ["y", "x"], BASE) == "y"
    candidates["y"]["predicate_count"] = 2
    assert choose(candidates, scores, ["y", "x"], BASE) == "x"


def test_screening_distinctness_and_changed_refinement_inputs():
    record = validate_record(fixture_row(), 1, BASE)
    result = evaluate(record, weights([1, 0, 0, 0, 0]))
    assert result["screening_order_changed"] is True
    assert result["screening_pair_changed"] is False
    assert result["requires_refinement_regeneration_for_end_to_end_claim"] is True
    candidates = copy.deepcopy(record.candidates)
    candidates["c1"]["selected_source_ids"] = candidates["c0"]["selected_source_ids"]
    got = top_two(candidates, record.final_scores, ["c0", "c1", "c2"], BASE)
    assert got == ["c2", "c1"]


def test_semantic_graph_identity_ignores_local_ids_but_preserves_dependencies():
    first = [predicate("e1", ["p1"], content="premise"), predicate("e2", ["p2"], ["e1"], "conclusion")]
    second = [predicate("x", ["p2"], ["y"], "conclusion"), predicate("y", ["p1"], content="premise")]
    assert semantic_signature(first) == semantic_signature(second)
    second[0]["depends_on"] = []
    assert semantic_signature(first) != semantic_signature(second)
    with pytest.raises(ValueError, match="Unknown"):
        semantic_signature([predicate("e1", ["p1"], ["absent"])])
    with pytest.raises(ValueError, match="Cyclic"):
        semantic_signature([predicate("e1", ["p1"], ["e1"])])


@pytest.mark.parametrize("mutation", ["wrong_winner", "wrong_utility", "bad_provenance", "empty_pool", "changed_pess", "missing_score", "wrong_top_two"])
def test_inconsistent_artifacts_are_rejected(mutation):
    row = fixture_row()
    artifact = row["predicate_distillation_artifacts"]
    if mutation == "wrong_winner":
        artifact["selected_candidate_id"] = "c0"
    elif mutation == "wrong_utility":
        artifact["final_evaluation"]["scores"]["c0"]["utility"] = 1
    elif mutation == "bad_provenance":
        artifact["candidates"][0]["semantic_predicates"][0]["metadata"]["provenance_ids"].append("invented")
    elif mutation == "empty_pool":
        artifact["final_selection_gate"]["selection_pool_candidate_ids"] = []
    elif mutation == "changed_pess":
        row["essential_predicates"] = []
    elif mutation == "missing_score":
        del artifact["final_evaluation"]["scores"]["c0"]["importance"]
    else:
        artifact["refinement_input_candidate_ids"] = ["c0", "c1"]
    with pytest.raises(ValueError):
        validate_record(row, 1, BASE)


def test_input_audit_never_silently_drops_eligible_failures(tmp_path):
    file = tmp_path / "source.jsonl"
    good, bad = fixture_row(), fixture_row("bad")
    bad["essential_predicates"] = []
    excluded = {"id": "excluded", "statistics_eligible": False, "skip_reason": "old failure"}
    file.write_text("\n".join(map(json.dumps, [good, bad, excluded])))
    records, audit = load_source(file, BASE, 2)
    assert not records and audit["status"] == "failed"
    assert len(audit["eligible_artifact_failures"]) == 1
    assert audit["excluded_source_rows"][0]["id"] == "excluded"


def test_source_jaccard_empty_and_partial():
    assert source_jaccard([], []) == 1
    assert source_jaccard(["a", "b"], ["b", "c"]) == 1/3


def test_vectorized_engine_matches_scalar_with_ties():
    records = [validate_record(fixture_row(), 1, BASE)]
    matrix = [BASE, (.2,)*5, (1, 0, 0, 0, 0), (0, 0, 0, 0, 1)]
    metrics, _ = simulate(records, matrix)
    scalar = [evaluate(records[0], vector) for vector in matrix]
    for key in metrics:
        np.testing.assert_allclose(metrics[key], [row[key] for row in scalar])


def test_candidate_diversity_context_is_reported_without_gold():
    record = validate_record(fixture_row(), 1, BASE)
    pools, scores, pairs, summary = score_diagnostics([record])
    assert len(pools) == 1 and len(scores) == 3 and len(pairs) == 3
    assert 0 <= summary["pool_pairwise_source_jaccard_macro"] <= 1
    assert all("gold" not in key for row in pairs for key in row)


def test_bootstrap_is_degenerate_for_constant_values_and_paired_deltas():
    draws = np.random.default_rng(2026).integers(0, 2, (100, 2))
    assert mean_ci([1, 1], draws) == {"mean": 1, "ci95": [1, 1]}
    record = validate_record(fixture_row(), 1, BASE)
    stat = aggregate([evaluate(record, BASE)]*2, draws)
    assert stat["predicate_count_delta"] == {"mean": 0, "ci95": [0, 0]}


def settings(tmp_path):
    config = yaml.safe_load(Path("experiments/weight_sensitivity/config.yaml").read_text())
    source = tmp_path / "source.jsonl"
    source.write_text("\n".join(json.dumps(fixture_row(f"instance-{i}")) for i in range(2)))
    config.update(source_results=str(source), expected_n=2, output_root=str(tmp_path / "runs"), interpolation_steps=3)
    config["statistics"]["bootstrap_samples"] = 30
    config["random_sensitivity"].update(draws_per_radius=5, global_draws=8)
    config["grid"]["step"] = .2
    return config


def test_weight_generation_and_random_sampling_reproducible(tmp_path):
    config = settings(tmp_path)
    schemes = weight_schemes(config)
    assert len(schemes) == 4+10+3
    assert all(abs(sum(row["weights"])-1) < 1e-12 for row in schemes)
    first, second = list(random_families(config, BASE)), list(random_families(config, BASE))
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_allclose(a[1].sum(axis=1), 1)
    assert all(min(row["weights"]) >= 0 for row in grid_weights(config))


def test_complete_offline_run_outputs_and_manifest_guard(tmp_path):
    config = settings(tmp_path)
    file = tmp_path / "config.yaml"
    file.write_text(yaml.safe_dump(config))
    output = main(["--config", str(file), "--run-name", "test"])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["n"] == 2 and summary["api_calls"] == 0
    assert summary["quality_or_coverage_results"] is None
    assert len((output / "per_instance.jsonl").read_text().splitlines()) == 2*(4+10+3)
    assert (output.parent / "test_bundle.zip").is_file()
    assert len(list((output / "figures").glob("*.svg"))) == 4
    for figure in (output / "figures").glob("*.svg"):
        assert ET.parse(figure).getroot().tag.endswith("svg")
    assert "fixed-candidate-pool" in (output / "tables.md").read_text()
    before = (output / "summary.json").read_bytes()
    main(["--config", str(file), "--run-name", "test"])
    assert (output / "summary.json").read_bytes() == before
    config["statistics"]["seed"] += 1
    file.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="new --run-name"):
        main(["--config", str(file), "--run-name", "test"])
    assert (output / "summary.json").read_bytes() == before


def test_audit_can_continue_and_limit_is_explicit(tmp_path):
    config = settings(tmp_path)
    file = tmp_path / "config.yaml"
    file.write_text(yaml.safe_dump(config))
    output = main(["--config", str(file), "--stage", "audit", "--limit", "1", "--run-name", "audit"])
    assert not (output / "summary.json").exists()
    main(["--config", str(file), "--limit", "1", "--run-name", "audit"])
    assert json.loads((output / "summary.json").read_text())["n"] == 1


def test_path_traversal_run_name_is_rejected():
    with pytest.raises(SystemExit):
        main(["--run-name", "../elsewhere"])

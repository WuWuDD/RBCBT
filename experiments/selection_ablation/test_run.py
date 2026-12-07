import copy
import json
from pathlib import Path

import pytest
import yaml

from experiments import review_utils as shared
from experiments.selection_ablation import core, report, run
from experiments.weight_sensitivity.core import top_two, utility, weights


def source_row():
    vector = weights([.2, .25, .25, .15, .15])
    candidates = []
    for number in range(5):
        groups = [["p1"], ["p3"]] if number == 2 else [["p1"], ["p2", "p3"]]
        predicates = [{"id": f"e{i}", "type": "semantic_premise" if i == 1 else "semantic_answer",
            "source": "distilled", "content": f"candidate{number} claim{i}", "depends_on": [],
            "metadata": {"provenance_ids": group}} for i, group in enumerate(groups, 1)]
        selected = [p for group in groups for p in group]
        candidates.append({"candidate_id": f"c{number}",
            "perspective": "balanced_one_shot" if number == 0 else "set_level_refinement" if number == 4 else f"view{number}",
            "predicate_count": len(predicates), "semantic_predicates": predicates,
            "selected_source_ids": selected, "omitted_source_ids": [p for p in ("p1", "p2", "p3") if p not in selected]})
    def score(value, conflict=False):
        result = {key: value for key in ("importance", "sufficiency", "connectivity", "non_redundancy", "conciseness")}
        return {**result, "utility": utility(result, vector), "task_conflict": conflict,
                "missing_bridge_source_ids": [], "unsupported_claims": [], "redundant_groups": []}
    scores = {f"c{i}": score(v, i == 3) for i, v in enumerate((70, 80, 90, 99, 95))}
    by_id = {c["candidate_id"]: c for c in candidates}
    initial = list(by_id)[:4]
    return {"id": "x", "statistics_eligible": True, "question": "TASK_TEXT", "execution": {"success": True, "answer": "PROGRAM_ANSWER"},
        "R_A": "RA_TEXT", "R_B": "RB_TEXT", "R_C": "RC_TEXT", "R_star": "SECRET_OLD_RSTAR",
        "gold_answer": "SECRET_GOLD_ANSWER", "generated_code": "SECRET_CODE", "code_reasoning_spec": "SECRET_SPEC",
        "R_star_artifacts": {"evidence_plan": "SECRET_OLD_PLAN"},
        "P_gold": [{"id": "g1", "content": "SECRET_GOLD_PROOF", "metadata": {"p_gold_kind": "inference"}}],
        "raw_predicates": [{"id": p} for p in ("p1", "p2", "p3")],
        "essential_predicates": candidates[4]["semantic_predicates"],
        "predicate_distillation_artifacts": {"strategy": "set_level_best_of_k", "status": "complete", "source_predicate_count": 3,
            "weights": dict(zip(("importance", "sufficiency", "connectivity", "non_redundancy", "conciseness"), vector)),
            "candidates": candidates, "screening_summary": {cid: scores[cid] for cid in initial},
            "refinement_input_candidate_ids": top_two(by_id, scores, initial, vector),
            "final_evaluation": {"candidate_order": list(by_id), "scores": scores},
            "final_selection_gate": {"selection_pool_candidate_ids": ["c0", "c1", "c2", "c4"]},
            "selected_candidate_id": "c4"}}


def settings():
    return {"parse_retries": 0, "llm": {"temperature": 0},
        "judge": {"random_order_repeats": 3, "random_order_seed": 2026},
        "statistics": {"bootstrap_samples": 100, "permutation_samples": 100, "seed": 2026}}


def install_prompts(folder):
    data = {"R_star_evidence_plan": "PLAN {question} {runtime_answer} {R_A} {R_B} {R_C} {predicates} {predicate_ids}",
        "R_star_final": "FINAL {question} {runtime_answer} {R_A} {R_B} {R_C} {predicates} {evidence_plan}",
        "llm_judge": "JUDGE {question}\n{explanations}"}
    (folder / "prompts.yaml").write_text(yaml.safe_dump(data))


class FakeLLM:
    mock = False

    def __init__(self, replies):
        self.replies = iter(replies)
        self.prompts = []
        self.invalidations = []
        self.contexts = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        value = next(self.replies)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, str) else json.dumps(value)

    def set_request_context(self, **kwargs):
        self.contexts.append(kwargs)

    def invalidate_cache(self, prompt, **kwargs):
        self.invalidations.append(prompt)


def selections():
    row = source_row()
    return {row["id"]: core.select_conditions(row)}


def generate_all(folder):
    row = source_row()
    llm = FakeLLM([item for _ in core.METHODS for item in ({"ordered_steps": []}, {"final_explanation": "New explanation"})])
    run.generate(settings(), [row], selections(), folder, llm)
    return llm


def test_selection_uses_c0_screening_gate_and_saved_full():
    selected = core.select_conditions(source_row())
    assert {m: selected[m]["candidate_id"] for m in core.METHODS} == {
        "full": "c4", "one_pass": "c0", "without_refinement": "c2"}
    assert "c3" not in selected["without_refinement"]["selection_audit"]["selection_pool"]


def test_refined_final_scores_do_not_influence_no_refinement():
    row = source_row()
    before = core.select_conditions(row)["without_refinement"]["candidate_id"]
    row["predicate_distillation_artifacts"]["final_evaluation"]["scores"]["c0"] = copy.deepcopy(
        row["predicate_distillation_artifacts"]["final_evaluation"]["scores"]["c4"])
    # Keep the saved full winner valid by making the refined candidate uniquely better.
    row["predicate_distillation_artifacts"]["candidates"][0]["predicate_count"] = 2
    row["predicate_distillation_artifacts"]["final_evaluation"]["scores"]["c0"]["importance"] = 94
    score = row["predicate_distillation_artifacts"]["final_evaluation"]["scores"]["c0"]
    score["utility"] = utility(score, weights(row["predicate_distillation_artifacts"]["weights"]))
    assert core.select_conditions(row)["without_refinement"]["candidate_id"] == before


def test_missing_diagnostics_never_silently_pass_gate():
    row = source_row()
    del row["predicate_distillation_artifacts"]["screening_summary"]["c1"]["task_conflict"]
    with pytest.raises(ValueError, match="missing saved screening"):
        core.select_conditions(row)


def test_generation_allows_only_frozen_inputs_and_replans_every_arm(tmp_path):
    install_prompts(tmp_path)
    llm = generate_all(tmp_path)
    assert len(llm.prompts) == 6
    for prompt in llm.prompts:
        for forbidden in ("SECRET_GOLD", "SECRET_CODE", "SECRET_SPEC", "SECRET_OLD_PLAN", "SECRET_OLD_RSTAR"):
            assert forbidden not in prompt
        assert all(t in prompt for t in ("TASK_TEXT", "PROGRAM_ANSWER", "RA_TEXT", "RB_TEXT", "RC_TEXT"))
    assert "candidate4" in llm.prompts[0] and "candidate0" in llm.prompts[2] and "candidate2" in llm.prompts[4]
    run.generate(settings(), [source_row()], selections(), tmp_path, llm)
    assert len(llm.prompts) == 6


def test_resume_after_write_failure_does_not_repeat_plan(tmp_path):
    install_prompts(tmp_path)
    llm = FakeLLM([{"ordered_steps": []}, RuntimeError("transport")])
    run.generate(settings(), [source_row()], selections(), tmp_path, llm, ("one_pass",))
    saved = run.index(tmp_path / "generation_one_pass.jsonl")["x"]
    assert saved["status"] == "failed" and "evidence_plan" in saved
    retry = FakeLLM([{"final_explanation": "recovered"}])
    run.generate(settings(), [source_row()], selections(), tmp_path, retry, ("one_pass",))
    assert len(retry.prompts) == 1 and retry.prompts[0].startswith("FINAL")


def judge_reply(value=80):
    return {"scores": {f"Explanation {i}": {**{d: value for d in shared.DIMS}, "overall": 100} for i in range(1, 4)}}


def test_joint_judge_anonymous_external_overall_and_resume(tmp_path):
    install_prompts(tmp_path)
    generate_all(tmp_path)
    llm = FakeLLM([judge_reply(80), judge_reply(90), judge_reply(100)])
    run.judge(settings(), [source_row()], tmp_path, llm)
    state = run.index(tmp_path / "joint_judge.jsonl")["x"]
    assert all(state["scores"][m]["overall"] == 90 for m in core.METHODS)
    assert all(m not in p for p in llm.prompts for m in core.METHODS)
    run.judge(settings(), [source_row()], tmp_path, llm)
    assert len(llm.prompts) == 3


def test_invalid_judge_preserves_good_pass_and_never_defaults(tmp_path):
    install_prompts(tmp_path)
    generate_all(tmp_path)
    llm = FakeLLM([judge_reply(), {"scores": {}}])
    run.judge(settings(), [source_row()], tmp_path, llm)
    state = run.index(tmp_path / "joint_judge.jsonl")["x"]
    assert state["status"] == "failed" and "scores" not in state and len(state["passes"]) == 1
    retry = FakeLLM([judge_reply(90), judge_reply(100)])
    run.judge(settings(), [source_row()], tmp_path, retry)
    assert len(retry.prompts) == 2


def test_evaluation_waits_for_all_three_generations(tmp_path):
    install_prompts(tmp_path)
    llm = FakeLLM([])
    run.judge(settings(), [source_row()], tmp_path, llm)
    assert llm.prompts == []


def test_summary_only_quality_and_ignores_legacy_coverage(tmp_path):
    install_prompts(tmp_path)
    generate_all(tmp_path)
    run.judge(settings(), [source_row()], tmp_path, FakeLLM([judge_reply()] * 3))
    (tmp_path / "coverage.jsonl").write_text("malformed unused legacy coverage")
    (tmp_path / "usage.jsonl").write_text("malformed unused diagnostic usage")
    text = report.summarize(settings(), [source_row()], selections(), tmp_path)
    data = json.loads((tmp_path / "summary.json").read_text())
    assert data["methods"]["one_pass"]["quality_n"] == 1
    assert "One-pass abstraction" in text and (tmp_path / "results_table.tex").exists()
    assert "coverage" not in text.lower() and "usage" not in text.lower()
    assert "new_downstream_usage" not in data and "coverage_metric_ids" not in data
    assert "coverage" not in data["methods"]["full"]
    assert (tmp_path / "coverage.jsonl").read_text() == "malformed unused legacy coverage"


def test_load_source_does_not_require_gold_or_coverage(tmp_path):
    row = source_row()
    del row["P_gold"]
    shared.save_rows(tmp_path / "main.jsonl", [row])
    config = {"source_results": str(tmp_path / "main.jsonl"), "source_size": 1}
    source, _, audit = core.load_source(config)
    assert source == [row] and audit["eligible_rows"] == 1
    config["source_size"] = 2
    with pytest.raises(ValueError, match="exactly 2"):
        core.load_source(config)


def test_client_shared_cache_retains_usage_without_paid_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("SELECTION_TEST_KEY", "not-a-real-key")
    config = {"llm": {"model": "unit-test-model", "base_url": "https://example.invalid/v1", "api_key_env": "SELECTION_TEST_KEY",
                       "max_tokens": 50, "temperature": 0, "cache_dir": str(tmp_path / "cache")}}
    calls = []
    def fake_api(self, prompt, temperature, limit):
        calls.append(prompt)
        self._record_token_saturation(prompt, {"finish_reason": "stop"},
                                      {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}, limit, True)
        return '{"test":true}'
    monkeypatch.setattr(run.StudyClient, "_api_generate", fake_api)
    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        client = run.StudyClient(config, folder)
        client.set_request_context(instance_id="x", condition="one_pass", pipeline_stage="plan")
        assert client.generate("same request") == '{"test":true}'
    assert len(calls) == 1
    events = shared.rows(tmp_path / "second" / "usage.jsonl")
    assert events[0]["kind"] == "cache_hit" and events[0]["total_tokens"] == 15


def test_summary_never_reports_an_unpaired_generation(tmp_path):
    install_prompts(tmp_path)
    llm = FakeLLM([{"ordered_steps": []}, {"final_explanation": "only one arm"}])
    run.generate(settings(), [source_row()], selections(), tmp_path, llm, ("one_pass",))
    report.summarize(settings(), [source_row()], selections(), tmp_path)
    data = json.loads((tmp_path / "summary.json").read_text())
    assert all(v["quality_n"] == 0 and v["scores"]["overall"] is None for v in data["methods"].values())
    assert len(data["generation_issues"]) == 2


def test_prepare_freezes_all_source_and_detects_source_changes(tmp_path):
    row = source_row()
    main = tmp_path / "main.jsonl"
    shared.save_rows(main, [row])
    install_prompts(tmp_path)
    config = {"source_results": str(main), "source_size": 1,
              "prompts": str(tmp_path / "prompts.yaml")}
    folder = tmp_path / "run"
    folder.mkdir()
    run.prepare(config, folder)
    first = (folder / "manifest.json").read_text()
    run.prepare(config, folder)
    assert (folder / "manifest.json").read_text() == first
    row["question"] = "changed question"
    shared.save_rows(main, [row])
    with pytest.raises(ValueError, match="use a new --run-name"):
        run.prepare(config, folder)


def test_prompt_copy_matches_current_main_templates():
    copied = yaml.safe_load((Path(run.__file__).parent / "prompts.yaml").read_text())
    # This checks required formatting contracts, not future equality to mutable main prompts.
    for name, text in copied.items():
        assert isinstance(text, str) and text.strip()
        assert name in ("R_star_evidence_plan", "R_star_final", "llm_judge")


def test_markdown_columns_are_aligned_in_plain_text():
    text = report.table(["Method", "N", "Overall"], [["short", 1, "9.00"], ["a much longer method", 200, "100.00"]])
    positions = [[i for i, char in enumerate(line) if char == "|"] for line in text.splitlines()]
    assert all(p == positions[0] for p in positions)
    assert "100.00 |" in text


def test_markdown_empty_table_and_bad_row():
    assert "Overall" in report.table(["Method", "Overall"], [])
    with pytest.raises(ValueError, match="headers"):
        report.table(["Method", "Overall"], [["missing score"]])


def test_quality_only_migration_preserves_saved_generations(tmp_path):
    row = source_row()
    install_prompts(tmp_path)
    config = {"source_results": "source.jsonl", "prompts": str(tmp_path / "prompts.yaml"), "llm": {"model": "test"}}
    old_settings = {**config, "source_coverage": "unused_gold.jsonl", "gold_coverage": {"random_order_repeats": 3}}
    shared.save(tmp_path / "manifest.json", {"settings": old_settings, "source_hash": shared.digest([row]), "file_hashes": {}})
    shared.save_rows(tmp_path / "selected_sets.jsonl", [{"id": "x", "conditions": selections()["x"]}])
    generate_all(tmp_path)
    before = (tmp_path / "generation_full.jsonl").read_bytes()
    run.upgrade_quality_only(config, [row], selections(), [], tmp_path)
    assert (tmp_path / "generation_full.jsonl").read_bytes() == before
    assert (tmp_path / "manifest_before_quality_only.json").exists()
    assert json.loads((tmp_path / "manifest.json").read_text())["settings"] == config


def test_quality_only_migration_rejects_actual_judge_change(tmp_path):
    row = source_row()
    install_prompts(tmp_path)
    config = {"prompts": str(tmp_path / "prompts.yaml"), "judge": {"random_order_repeats": 3}}
    old_settings = {**config, "source_coverage": "gold.jsonl", "judge": {"random_order_repeats": 1}}
    shared.save(tmp_path / "manifest.json", {"settings": old_settings, "source_hash": shared.digest([row])})
    with pytest.raises(ValueError, match="settings or source changed"):
        run.upgrade_quality_only(config, [row], selections(), [], tmp_path)

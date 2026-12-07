"""Offline checks for generic Self-Refine, resume, evaluation, and usage."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.candidate_controls import run
from experiments.candidate_controls.client import CandidateClient
from experiments.candidate_controls.common import parse_object, save_jsonl


def settings() -> dict:
    path = run.project_path("experiments/candidate_controls/config.yaml")
    value = run.read_yaml(path)
    value["config_file"] = str(path)
    value["search"]["refine_rounds"] = 1
    value["judge"]["random_order_repeats"] = 1
    value["statistics"].update({"bootstrap_samples": 20, "permutation_samples": 20})
    return value


def source() -> list[dict]:
    return [{"id": "test-1", "question": "What follows from the provided evidence?",
             "gold_answer": "SECRET_GOLD", "R_star": "SECRET_FROZEN text has six distinct words"}]


class FakeClient:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.context: dict = {}
        self.calls: list[tuple[str, dict, float]] = []
        self.events: list[dict] = []

    def set_request_context(self, **context) -> None:
        self.context = context

    def generate(self, prompt: str, temperature=0.0, **_) -> str:
        self.calls.append((prompt, dict(self.context), temperature))
        self.events.append({**self.context, "kind": "api_response", "total_tokens": 100,
                            "prompt_tokens": 60, "completion_tokens": 40, "reasoning_tokens": 10})
        save_jsonl(self.path, self.events)
        stage = self.context["pipeline_stage"]
        if stage == "self_refine_initial":
            return json.dumps({"answer": "initial", "explanation": "initial supported explanation"})
        if stage.startswith("self_refine_feedback_"):
            return json.dumps({"issues": [], "feedback": "Preserve supported reasoning"})
        if stage.startswith("self_refine_revise_"):
            return json.dumps({"answer": "revised", "explanation": "revised supported explanation"})
        if stage.startswith("candidate_final_"):
            return json.dumps({"answer": "final", "explanation": "final explanation has six useful words"})
        if stage == "R_A_length_matched":
            return "direct explanation has six useful words"
        if stage == "candidate_joint_judge":
            labels = re.findall(r"\[(Explanation \d+)\]", prompt)
            return json.dumps({"scores": {label: {metric: 75 for metric in run.DIMENSIONS[:-1]}
                                           for label in labels}})
        raise AssertionError(stage)

    def invalidate_cache(self, *_, **__) -> None:
        pass


@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_complete_flow_and_resume(tmp_path: Path, rounds: int) -> None:
    config = settings()
    config["search"]["refine_rounds"] = rounds
    run.validate_settings(config)
    expected = 4 + 2 * rounds
    manifest = {"design": "self_refine", "budget_reference": {"combined_generation_target_tokens": expected * 100}}
    llm = FakeClient(tmp_path / "usage_events.jsonl")
    result = run.run_all(config, tmp_path, source(), 1, llm, manifest)
    state = run.stored_rows(tmp_path / "search_results.jsonl")["test-1"]
    assert len(state["checkpoints"]) == rounds + 1
    assert "candidates" not in state and "selection" not in state
    stages = [context["pipeline_stage"] for _, context, _ in llm.calls]
    assert stages.count("self_refine_initial") == 1
    assert not any(stage.startswith("candidate_generate_") or stage == "candidate_select" for stage in stages)
    assert all(temperature == 0 for _, _, temperature in llm.calls)
    assert len(llm.calls) == expected + 1
    assert result["expected_calls"] == {
        "per_final_arm": 2 + 2 * rounds, "combined_generation": expected,
        "note": "Includes initial, feedback/revision pairs, final writes, and direct; excludes retries and judge"}
    assert result["jointly_judged_n"] == 1 and set(result["scores"]) == set(run.METHODS)
    assert result["budget_match"]["measured_combined_tokens_mean"] == expected * 100
    assert result["budget_match"]["within_tolerance"] is True
    assert result["generation_usage"][run.MATCHED]["total_tokens_mean_paired"] == (2 + 2 * rounds) * 100
    for prompt, context, _ in llm.calls:
        if context["pipeline_stage"] != "candidate_joint_judge":
            assert "SECRET_GOLD" not in prompt and "SECRET_FROZEN" not in prompt
    finals = {context["pipeline_stage"]: prompt for prompt, context, _ in llm.calls
              if context["pipeline_stage"].startswith("candidate_final_")}
    assert "6 words" in finals["candidate_final_matched"]
    assert "6 words" not in finals["candidate_final_unmatched"]
    direct_prompt = next(prompt for prompt, context, _ in llm.calls
                         if context["pipeline_stage"] == "R_A_length_matched")
    assert "Target 6 words" in direct_prompt
    assert "within 10% above or below" in direct_prompt
    count = len(llm.calls)
    run.run_all(config, tmp_path, source(), 1, llm, manifest)
    assert len(llm.calls) == count
    assert config["search"]["refinement_label"] in (tmp_path / "results_table.md").read_text()
    assert result["refinement_activity"]["mean_completed_rounds"] == rounds
    assert result["refinement_activity"]["mean_no_issue_rounds"] == rounds
    assert result["refinement_activity"]["mean_unchanged_rounds"] == max(0, rounds - 1)
    assert result["incomplete_ids"] == []


def test_no_reference_does_not_claim_budget_matching(tmp_path: Path) -> None:
    config = settings()
    reference = run.budget_reference(config)
    assert reference["combined_generation_target_tokens"] is None
    llm = FakeClient(tmp_path / "usage_events.jsonl")
    result = run.run_all(config, tmp_path, source(), 1, llm, {"design": "self_refine", "budget_reference": reference})
    assert result["budget_match"]["within_tolerance"] is None
    assert "token matching is unverified" in (tmp_path / "results_table.md").read_text()


def test_refinement_cost_calibration_and_cached_equivalents(tmp_path: Path) -> None:
    config = settings()
    config["search"]["refine_rounds"] = 2
    llm = FakeClient(tmp_path / "usage_events.jsonl")
    manifest = {"design": "self_refine", "budget_reference": {"combined_generation_target_tokens": 1200}}
    result = run.run_all(config, tmp_path, source(), 1, llm, manifest)
    assert result["budget_match"]["suggested_refine_rounds"] == 4
    for event in llm.events:
        if event["pipeline_stage"] == "self_refine_initial":
            event["kind"] = "cache_hit"
    save_jsonl(llm.path, llm.events)
    report, budget = run.token_report(config, tmp_path, source(), {"test-1"}, manifest)
    assert budget["measured_combined_tokens_mean"] == 800
    assert budget["measured_combined_actual_api_tokens_mean"] == 700
    assert report[run.MATCHED]["total_tokens_mean_paired"] == 600
    assert report[run.MATCHED]["actual_api_tokens_mean_paired"] == 500
    save_jsonl(llm.path, [event for event in llm.events if event["pipeline_stage"] != "self_refine_revise_1"])
    report, budget = run.token_report(config, tmp_path, source(), {"test-1"}, manifest)
    assert report[run.MATCHED]["total_tokens_mean_paired"] is None
    assert budget["measured_combined_tokens_mean"] is None


def test_resume_keeps_pending_feedback(tmp_path: Path, monkeypatch) -> None:
    config = settings()
    llm = FakeClient(tmp_path / "usage_events.jsonl")
    original = llm.generate

    def interrupted(prompt, **kwargs):
        if llm.context["pipeline_stage"] == "self_refine_revise_1":
            raise RuntimeError("temporary failure")
        return original(prompt, **kwargs)

    monkeypatch.setattr(llm, "generate", interrupted)
    run.search_stage(config, tmp_path, source(), 1, llm, {"design": "self_refine"})
    partial = run.stored_rows(tmp_path / "search_results.jsonl")["test-1"]
    assert partial["status"] == "failed" and partial["pending_feedback"]["round"] == 1
    monkeypatch.setattr(llm, "generate", original)
    run.search_stage(config, tmp_path, source(), 1, llm, {"design": "self_refine"})
    assert sum(context["pipeline_stage"] == "self_refine_feedback_1" for _, context, _ in llm.calls) == 1
    assert run.stored_rows(tmp_path / "search_results.jsonl")["test-1"]["status"] == "complete"


def test_manifest_rejects_changed_rounds(tmp_path: Path) -> None:
    config = settings()
    first = run.prepare(config, tmp_path, source())
    assert run.prepare(config, tmp_path, source()) == first
    config["search"]["refine_rounds"] += 1
    with pytest.raises(ValueError, match="Use a new"):
        run.prepare(config, tmp_path, source())


def test_local_usage_client_preserves_cached_usage(tmp_path: Path, monkeypatch) -> None:
    client = CandidateClient(api_key="test", model="test", mock=False, cache_dir=tmp_path / "cache",
                             usage_path=tmp_path / "usage.jsonl")

    def fake_api(prompt, temperature, max_tokens):
        client._record_token_saturation(prompt, {"finish_reason": "stop"},
                                        {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12,
                                         "completion_tokens_details": {"reasoning_tokens": 2}}, max_tokens, True)
        return "generated text"

    monkeypatch.setattr(client, "_api_generate", fake_api)
    client.set_request_context(instance_id="test", pipeline_stage="self_refine_initial")
    client.generate("same prompt")
    client.generate("same prompt")
    result = run.complete_usage(client.events)
    assert result["total_tokens"] == 24 and result["api_total_tokens"] == 12
    assert result["cache_hits"] == 1


@pytest.mark.parametrize("feedback", [[], {}, 1])
def test_nontext_feedback_is_rejected(feedback) -> None:
    with pytest.raises(ValueError, match="feedback must be a string"):
        parse_object(json.dumps({"issues": [], "feedback": feedback}), ("issues", "feedback"))


@pytest.mark.parametrize("payload", [{"issues": []}, {"issues": [], "feedback": ""},
                                     {"issues": [], "feedback": "   "}])
def test_no_issue_review_allows_empty_feedback_without_fabrication(payload) -> None:
    result = parse_object(json.dumps(payload), ("issues", "feedback"))
    assert result == payload


@pytest.mark.parametrize("payload", [{"issues": ["Missing bridge"]},
                                     {"issues": ["Missing bridge"], "feedback": ""},
                                     {"issues": [], "feedback": None},
                                     {"feedback": ""}, {"issues": "[]", "feedback": ""},
                                     {"issues": [], "feedback": "", "answer": ""}])
def test_empty_feedback_exception_does_not_accept_invalid_outputs(payload) -> None:
    fields = ("issues", "feedback", "answer") if "answer" in payload else ("issues", "feedback")
    with pytest.raises(ValueError):
        parse_object(json.dumps(payload), fields)


def test_empty_no_issue_feedback_runs_refinement_without_retries(tmp_path: Path, monkeypatch) -> None:
    config = settings()
    llm = FakeClient(tmp_path / "usage_events.jsonl")
    original = llm.generate

    def no_issues(prompt, **kwargs):
        value = original(prompt, **kwargs)
        if llm.context["pipeline_stage"].startswith("self_refine_feedback_"):
            return '{"issues": [], "feedback": ""}'
        return value

    monkeypatch.setattr(llm, "generate", no_issues)
    run.search_stage(config, tmp_path, source(), 1, llm, {"design": "test"})
    state = run.stored_rows(tmp_path / "search_results.jsonl")["test-1"]
    assert state["status"] == "complete"
    assert state["checkpoints"][1]["feedback"] == {"issues": [], "feedback": ""}
    assert len(llm.calls) == 3


def test_at_most_one_issue_is_validated_without_truncating_feedback() -> None:
    payload = '{"issues": ["first", "second"], "feedback": "address both"}'
    with pytest.raises(ValueError, match="more than 1 issues"):
        parse_object(payload, ("issues", "feedback"), max_feedback_issues=1)
    assert len(parse_object(payload, ("issues", "feedback"), max_feedback_issues=None)["issues"]) == 2
    with pytest.raises(ValueError):
        parse_object('{"issues": [" "], "feedback": "something"}', ("issues", "feedback"))


def test_preflight_reports_bad_placeholders_before_generation(tmp_path: Path) -> None:
    import yaml
    config = settings()
    path = tmp_path / "prompts.yaml"
    templates = run.read_yaml(run.project_path(config["prompts"]))
    templates["self_refine_feedback"] += "\n{missing_field}\n"
    path.write_text(yaml.safe_dump(templates))
    config["prompts"] = str(path)
    with pytest.raises(ValueError, match="Cannot format prompt self_refine_feedback"):
        run.preflight_prompts(config)


def test_prompt_snapshots_freeze_inflight_stage_inputs(tmp_path: Path) -> None:
    import yaml

    config = settings()
    generation = tmp_path / "prompts.yaml"
    generation.write_text(run.project_path(config["prompts"]).read_text())
    config["prompts"] = str(generation)
    folder = tmp_path / "run"
    manifest = run.prepare(config, folder, source())
    original = generation.read_text()
    assert (folder / "prompts_snapshot.yaml").read_text() == original
    templates = run.read_yaml(generation)
    templates["self_refine_feedback"] += "\nCHANGED_LIVE_PROMPT\n"
    generation.write_text(yaml.safe_dump(templates))
    llm = FakeClient(folder / "usage_events.jsonl")
    run.search_stage(config, folder, source(), 1, llm, manifest)
    assert not any("CHANGED_LIVE_PROMPT" in prompt for prompt, _, _ in llm.calls)
    with pytest.raises(ValueError, match="Use a new"):
        run.prepare(config, folder, source())


def test_revision_activity_reports_changes_without_filtering() -> None:
    previous = {"answer": "old", "explanation": "same"}
    output = {"answer": "new", "explanation": "same"}
    activity = run.revision_activity(previous, output, {"issues": []})
    assert activity == {"issue_count": 0, "no_issues": True, "answer_changed": True,
                        "explanation_changed": False, "unchanged": False}


def test_failed_judge_keeps_partial_results_and_reports_ids(tmp_path: Path, monkeypatch) -> None:
    config = settings()
    config["judge"]["parse_retries"] = 0
    llm = FakeClient(tmp_path / "usage_events.jsonl")
    original = llm.generate

    def bad_judge(prompt, **kwargs):
        text = original(prompt, **kwargs)
        return '{"scores": {}}' if llm.context["pipeline_stage"] == "candidate_joint_judge" else text

    monkeypatch.setattr(llm, "generate", bad_judge)
    result = run.run_all(config, tmp_path, source(), 1, llm,
                         {"design": "test", "budget_reference": {"combined_generation_target_tokens": None}})
    assert result["jointly_judged_n"] == 0
    assert result["incomplete_ids"] == ["test-1"]
    assert result["failure_counts"]["judge"] == 1
    assert result["scores"]["R_star_final"]["overall"] is None


@pytest.mark.parametrize("update", [{"strategy": "independent_candidates"}, {"num_candidates": 3},
                                  {"refine_rounds": -1}, {"parse_retries": -1}])
def test_obsolete_or_invalid_settings_rejected(update) -> None:
    config = settings()
    config["search"].update(update)
    with pytest.raises(ValueError):
        run.validate_settings(config)


def test_prompt_library_contains_only_active_templates() -> None:
    library = run.PromptLibrary(run.project_path(settings()["prompts"]))
    assert set(library.templates) == {
        "self_refine_initial", "self_refine_feedback", "self_refine_revise",
        "final_length_matched", "final_unconstrained", "R_A_length_matched"}
    for template in library.templates:
        rendered = library.format(template, question="TASK", current="SOLUTION", feedback="FEEDBACK", target_words=100)
        assert "TASK" in rendered


def test_cli_has_no_candidate_selection_options() -> None:
    result = subprocess.run([sys.executable, "-m", "experiments.candidate_controls.run", "--help"],
                            cwd=run.project_path("."), capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert "--refine-rounds" in result.stdout
    assert "--k" not in result.stdout and "--strategy" not in result.stdout


def test_cli_imports_without_other_experiment_folders() -> None:
    script = '''
import importlib.abc
import runpy
import sys
class BlockOtherExperiments(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("experiments.") and not fullname.startswith("experiments.candidate_controls"):
            raise ImportError("Unexpected dependency: " + fullname)
sys.meta_path.insert(0, BlockOtherExperiments())
sys.argv = ["candidate_controls", "--help"]
runpy.run_module("experiments.candidate_controls.run", run_name="__main__")
'''
    result = subprocess.run([sys.executable, "-c", script], cwd=run.project_path("."),
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr

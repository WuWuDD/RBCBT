import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import review_utils as common
from experiments.efficiency_audit import run as efficiency
from experiments.external_judges import run as external


def source(n=3):
    return [{"id": f"task-{index}", "question": f"Task {index}", "dataset": "entailmentbank_hard",
             "R_A": "A short explanation.", "R_star": "A more complete explanation.",
             "execution": {"success": True}, "statistics_eligible": True,
             "P_gold": [], "choices": None} for index in range(n)]


def settings():
    return {"repeat_blocks": 1, "order_seed": 2026, "parse_retries": 1,
            "judges": {name: {"model": name, "base_url": "https://example.invalid/v1"}
                       for name in ("one", "two")},
            "statistics": {"bootstrap_samples": 50, "permutation_samples": 100, "seed": 2026}}


class FakeJudge:
    calls = []

    def __init__(self, config, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.api_key = "NOT_A_REAL_KEY"
        self.context = {}

    def set_request_context(self, **context):
        self.context = context

    def generate(self, prompt, **kwargs):
        self.calls.append(prompt)
        values = {}
        for label in ("Explanation 1", "Explanation 2"):
            text = prompt.split(f"[{label}]\n")[1].split("\n\n")[0]
            score = 90 if "more complete" in text else 70
            values[label] = {key: score for key in common.DIMS}
        return json.dumps({"scores": values})


def prepare_fake_judges(tmp_path):
    data = source()
    common.save_rows(tmp_path / "source_snapshot.jsonl", data)
    (tmp_path / "prompts_snapshot.yaml").write_text(
        "llm_judge: |\n  Task: {question}\n  {explanations}\n")
    FakeJudge.calls = []
    return data


def test_real_rubric_preserved():
    assert common.read_yaml(common.path("experiments/external_judges/prompts.yaml"))["llm_judge"] == \
        common.read_yaml(common.path("experiments/spec_direct/evaluation_prompts.yaml"))["llm_judge"]


def test_balanced_orders_are_model_independent():
    a = external.orders("id", 2026, 3)
    assert a == external.orders("id", 2026, 3)
    for index in (0, 2, 4):
        assert a[index] == list(reversed(a[index + 1]))
    assert sum(order[0] == "R_star" for order in a) == 3


@pytest.mark.parametrize("raw", ["", "{}", '{"scores": {}}',
    '{"scores":{"Explanation 1":{"clarity":80},"Explanation 2":{}}}'])
def test_judge_never_defaults(raw):
    with pytest.raises((ValueError, TypeError)):
        external.parse_scores(raw, {"Explanation 1": "R_A", "Explanation 2": "R_star"})


def test_overall_is_computed_not_trusted():
    entry = {**dict(zip(common.DIMS, [10, 20, 30, 40])), "overall": 100}
    result = external.parse_scores(json.dumps({"scores": {"a": entry, "b": entry}}), {"a": "R_A", "b": "R_star"})
    assert result["R_star"]["overall"] == 25


def test_resume_and_smaller_limit_preserve_records(tmp_path):
    data = prepare_fake_judges(tmp_path)
    external.judge(settings(), tmp_path, data, ["one", "two"], FakeJudge)
    assert len(FakeJudge.calls) == 12
    external.judge(settings(), tmp_path, data[:1], ["one"], FakeJudge)
    assert len(FakeJudge.calls) == 12
    assert len(common.rows(tmp_path / "one/judgments.jsonl")) == 3
    result = external.summarize(settings(), tmp_path, data, ["one", "two"])
    assert result["common_n"] == 3
    assert result["judges"]["one"]["per_judge_pairs"]["R_star_minus_R_A"]["overall"]["mean_delta"] == 20
    assert result["agreement"]["one vs two"]["score_delta_direction_agreement"] == 1
    assert result["agreement"]["one vs two"]["delta_pearson_correlation"] is None
    assert "paired 95% ci" in (tmp_path / "tables.md").read_text().lower()
    assert (tmp_path / "tables.tex").exists()


def test_partial_pass_resumes_without_repeating_success(tmp_path):
    data = prepare_fake_judges(tmp_path)[:1]
    class FailSecond(FakeJudge):
        def generate(self, prompt, **kwargs):
            if self.context["pass_index"] == 1:
                raise RuntimeError("outage")
            return super().generate(prompt, **kwargs)
    external.judge(settings(), tmp_path, data, ["one"], FailSecond)
    saved = common.rows(tmp_path / "one/judgments.jsonl")[0]
    assert saved["status"] == "failed" and len(saved["passes"]) == 1
    assert "scores" not in saved
    before = len(FakeJudge.calls)
    external.judge(settings(), tmp_path, data, ["one"], FakeJudge)
    assert len(FakeJudge.calls) == before + 1
    assert common.rows(tmp_path / "one/judgments.jsonl")[0]["status"] == "complete"


def test_common_cohort_and_pending_are_explicit(tmp_path):
    data = prepare_fake_judges(tmp_path)
    external.judge(settings(), tmp_path, data, ["one"], FakeJudge)
    external.judge(settings(), tmp_path, data[:1], ["two"], FakeJudge)
    result = external.summarize(settings(), tmp_path, data, ["one", "two"])
    assert result["common_n"] == 1
    assert result["judges"]["one"]["per_judge_pairs"]["n"] == 3
    assert result["judges"]["one"]["common_pairs"]["n"] == 1
    assert len(result["judges"]["two"]["pending_ids"]) == 2


def test_incomplete_model_config_fails_before_calls(tmp_path):
    config = settings()
    config["judges"]["two"]["model"] = None
    data = prepare_fake_judges(tmp_path)
    with pytest.raises(ValueError, match="Fill model"):
        external.judge(config, tmp_path, data, ["one", "two"], FakeJudge)
    assert FakeJudge.calls == []


def test_measured_client_does_not_replay_cache_and_keeps_context(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_REVIEW_KEY", "secret")
    client = common.MeasuredClient({"api_key_env": "TEST_REVIEW_KEY", "model": "test-model",
                                    "base_url": "https://example.invalid/v1"}, tmp_path)
    count = []
    def api(prompt, temperature, limit):
        count.append(prompt)
        client._record_token_saturation(prompt, {"message": {"content": "text"}, "finish_reason": "stop"},
                                         {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                                          "completion_tokens_details": {"reasoning_tokens": 3}}, limit, True)
        return "text"
    monkeypatch.setattr(client, "_api_generate", api)
    client.set_request_context(instance_id="id", attempt=2)
    client.set_request_context(stage="main")
    assert client.generate("identical") == client.generate("identical") == "text"
    assert len(count) == 2
    result = common.usage(client.events)
    assert result["total_tokens"] == 30 and result["reasoning_tokens"] == 6
    assert all(event["attempt"] == "2" for event in client.events)
    assert "secret" not in (tmp_path / "api_events.jsonl").read_text()


def test_missing_usage_not_zero():
    result = common.usage([{"kind": "api_response", "prompt_tokens": 10},
                           {"kind": "api_response", "prompt_tokens": None}])
    assert result["prompt_tokens"] is None
    assert result["prompt_tokens_known_sum"] == 10
    assert result["total_tokens"] is None


def test_measurement_resumes_without_billing_again(tmp_path, monkeypatch):
    class Client:
        events = []
        api_key = "test"
        def set_request_context(self, **kwargs):
            pass
    client = Client()
    client.events = []
    calls = []
    def fake_run(instance, config, parts):
        assert config["skip_eval"] and config["skip_ablation"]
        assert instance.gold_answer is None and instance.gold_reasoning == []
        calls.append(instance.id)
        client.events.append({"kind": "api_response", "stage": "R_A_direct_explanation",
                              "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        client.direct_seconds = .1
        return {"statistics_eligible": True, "R_star": "generated", "execution": {"success": True}}
    monkeypatch.setattr(efficiency, "run_instance", fake_run)
    monkeypatch.setattr(efficiency, "components", lambda *args: {"code_generator": SimpleNamespace(last_code="answer=1")})
    data = [{key: row.get(key) for key in ("id", "dataset", "question", "choices", "P_gold")} for row in source()]
    config = {"skip_eval": True, "skip_ablation": True}
    efficiency.measure(data, config, tmp_path, client)
    efficiency.measure(data, config, tmp_path, client)
    assert len(calls) == 3
    summary = efficiency.summarize(data, tmp_path)
    assert summary["completed_n"] == 3
    assert summary["methods_successful_paired_cohort"]["R_star_pipeline"]["total_tokens"]["mean"] == 15


def test_manifest_and_run_lock(tmp_path):
    file = tmp_path / "input.txt"
    file.write_text("original")
    common.freeze(tmp_path, {"one": 1}, source(), [file])
    common.freeze(tmp_path, {"one": 1}, source(), [file])
    file.write_text("changed")
    with pytest.raises(ValueError, match="new --run-name"):
        common.freeze(tmp_path, {"one": 1}, source(), [file])
    with pytest.raises(ValueError, match="environment"):
        common.ensure_no_keys({"api_key": "literal-secret"})
    with common.run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another process"):
            with common.run_lock(tmp_path):
                pass


def test_source_validation_and_safe_error(tmp_path):
    file = tmp_path / "source.jsonl"
    data = source()
    common.save_rows(file, data)
    config = {"source_results": str(file), "source_size": 3}
    assert len(common.source_pool(config)) == 3
    data[1]["R_A"] = None
    common.save_rows(file, data)
    with pytest.raises(ValueError, match="Missing source"):
        common.source_pool(config)
    assert "sk-" not in common.safe_error(RuntimeError("key sk-abcdefghijklmnop"))


def test_full_generation_integration_without_network(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_REVIEW_KEY", "not-a-real-key")
    source_file = tmp_path / "source.jsonl"
    common.save_rows(source_file, source())
    config = common.read_yaml(common.path("experiments/efficiency_audit/config.yaml"))
    config.update(source_results=str(source_file), source_size=3)
    config["llm"]["api_key_env"] = "TEST_REVIEW_KEY"
    folder = tmp_path / "run"
    folder.mkdir()
    pool, generation = efficiency.prepare(config, folder)
    client = common.MeasuredClient(config["llm"], folder)
    def api(prompt, temperature, limit):
        stage = client.prompt_tags.get(common.digest(prompt))
        if stage == "code_reasoning_spec":
            response = json.dumps({"proposed_answer": "5", "ordered_steps": [
                {"step_id": "s1", "claim": "Add two and three.", "depends_on_steps": []}]})
        elif stage == "code_generation":
            response = "a = 2\nb = 3\ntotal = a + b\nanswer = total"
        else:
            response = client._mock_generate(prompt)
        client._record_token_saturation(prompt, {"message": {"content": response}, "finish_reason": "stop"},
                                        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}, limit, True)
        return response
    monkeypatch.setattr(client, "_api_generate", api)
    efficiency.measure(pool[:1], generation, folder, client)
    measured = common.rows(folder / "measurements.jsonl")[0]
    assert measured["status"] == "complete", measured
    stages = {event.get("stage") for event in common.rows(folder / "api_events.jsonl")}
    assert {"code_reasoning_spec", "code_generation", "predicate_set_evaluator",
            "predicate_set_refinement", "R_A_direct_explanation", "R_C_ast_backtranslation",
            "R_star_evidence_plan", "R_star_final"} <= stages
    assert not {"llm_judge", "gold_predicate_coverage", "predicate_match_sets_batch"} & stages
    assert measured["usage"]["total_tokens"] == measured["usage"]["api_responses"] * 15

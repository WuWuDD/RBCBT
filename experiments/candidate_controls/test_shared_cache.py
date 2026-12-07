import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from experiments.candidate_controls import run
from experiments.candidate_controls.cache_store import merge_run_caches
from experiments.candidate_controls.client import CandidateClient
from experiments.candidate_controls.common import complete_usage
from src.llm.client import EmptyLLMResponseError
from src.utils.hashing import stable_hash


def client(root, name="first", **kwargs):
    return CandidateClient(api_key="test", model=kwargs.pop("model", "model"),
                           base_url=kwargs.pop("base_url", "https://provider.example/v1"),
                           mock=False, cache_dir=root / "shared", usage_path=root / name / "usage.jsonl", **kwargs)


def fake_api(llm, response="saved response"):
    def generate(prompt, temperature, max_tokens):
        llm._record_token_saturation(prompt, {"finish_reason": "stop"},
                                    {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12,
                                     "completion_tokens_details": {"reasoning_tokens": 2}}, max_tokens, True)
        return response
    return generate


def test_new_run_reuses_response_and_usage_without_api(tmp_path, monkeypatch):
    first, second = client(tmp_path, "run1"), client(tmp_path, "run2")
    monkeypatch.setattr(first, "_api_generate", fake_api(first))
    monkeypatch.setattr(second, "_api_generate", lambda *_: pytest.fail("Cache hit must not call the API"))
    first.set_request_context(instance_id="old-id", pipeline_stage="self_refine_initial")
    second.set_request_context(instance_id="new-id", pipeline_stage="self_refine_initial")
    assert first.generate("identical request") == second.generate("identical request") == "saved response"
    usage = complete_usage(second.events)
    assert usage["total_tokens"] == 12
    assert usage["api_total_tokens"] == 0
    assert usage["cache_equivalent_tokens"] == 12
    assert second.events[0]["instance_id"] == "new-id"


def test_cache_identity_includes_provider_model_parameters_and_sample(tmp_path):
    first = client(tmp_path)
    key = first._cache_path("prompt", 0.0, 100)
    assert first._cache_path("different prompt", 0.0, 100) != key
    assert first._cache_path("prompt", 0.7, 100) != key
    assert first._cache_path("prompt", 0.0, 200) != key
    assert client(tmp_path, base_url="https://other.example/v1")._cache_path("prompt", 0.0, 100) != key
    assert client(tmp_path, model="other-model")._cache_path("prompt", 0.0, 100) != key
    assert client(tmp_path, reasoning_effort="low")._cache_path("prompt", 0.0, 100) != key
    assert client(tmp_path, base_url="https://provider.example/v1/")._cache_path("prompt", 0.0, 100) == key
    first.set_request_context(independent_sample="task/candidate/1")
    sample_key = first._cache_path("prompt", 0.0, 100)
    assert sample_key != key
    first.set_request_context(independent_sample="task/candidate/2")
    assert first._cache_path("prompt", 0.0, 100) != sample_key


def test_shared_response_and_usage_are_published_together(tmp_path, monkeypatch):
    llm = client(tmp_path)
    monkeypatch.setattr(llm, "_api_generate", fake_api(llm))
    llm.generate("task")
    entry = json.loads(llm._cache_path("task", 0.0, llm.default_max_tokens).read_text())
    assert entry["response"] == "saved response"
    assert entry["response_hash"] == stable_hash(entry["response"])
    assert entry["usage"]["total_tokens"] == 12
    assert "api_key" not in entry
    llm.invalidate_cache("task")
    assert not llm._cache_path("task", 0.0, llm.default_max_tokens).exists()


def test_concurrent_identical_requests_make_one_api_call(tmp_path, monkeypatch):
    first, second = client(tmp_path, "one"), client(tmp_path, "two")
    calls = []

    def install(llm):
        original = fake_api(llm)

        def delayed(*args):
            calls.append(1)
            time.sleep(0.1)
            return original(*args)

        monkeypatch.setattr(llm, "_api_generate", delayed)

    install(first)
    install(second)
    barrier = threading.Barrier(2)

    def generate(llm):
        barrier.wait()
        return llm.generate("same request")

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert list(executor.map(generate, (first, second))) == ["saved response", "saved response"]
    assert len(calls) == 1
    assert sum(complete_usage(llm.events)["cache_hits"] for llm in (first, second)) == 1


def legacy_run(root, name, key, response, *, event=True, provider="https://provider.example/v1"):
    folder = root / name
    (folder / "cache").mkdir(parents=True)
    manifest = {"llm": {"model": "model", "base_url": provider}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    original = folder / "cache" / f"{key}.txt"
    original.write_text(response)
    if event:
        (folder / "usage_events.jsonl").write_text(json.dumps({
            "kind": "api_response", "cache_key": key, "has_text": True,
            "model": "model", "base_url": provider,
            "prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12, "reasoning_tokens": 2}) + "\n")
    return original


def test_merge_legacy_cache_preserves_original_and_makes_cross_run_hits(tmp_path, monkeypatch):
    llm = client(tmp_path)
    key = llm._legacy_cache_key("task", 0.0, llm.default_max_tokens)
    original = legacy_run(tmp_path / "runs", "old", key, "legacy response")
    snapshot = original.read_bytes()
    report = merge_run_caches(tmp_path / "runs", tmp_path / "shared")
    assert report["imported"] == report["known_usage_imported"] == 1
    assert original.read_bytes() == snapshot
    monkeypatch.setattr(llm, "_api_generate", lambda *_: pytest.fail("Imported entry should hit"))
    assert llm.generate("task") == "legacy response"
    assert complete_usage(llm.events)["total_tokens"] == 12
    assert complete_usage(llm.events)["api_total_tokens"] == 0
    again = merge_run_caches(tmp_path / "runs", tmp_path / "shared")
    assert again["imported"] == 0 and again["duplicates"] == 1


def test_conflicting_legacy_responses_are_preserved_not_silently_overwritten(tmp_path):
    llm = client(tmp_path)
    key = llm._legacy_cache_key("task", 0.0, llm.default_max_tokens)
    a = legacy_run(tmp_path / "runs", "a", key, "first")
    b = legacy_run(tmp_path / "runs", "b", key, "second")
    import os
    os.utime(a, ns=(1_000_000_000, 1_000_000_000))
    os.utime(b, ns=(2_000_000_000, 2_000_000_000))
    report = merge_run_caches(tmp_path / "runs", tmp_path / "shared")
    assert report["imported"] == 1 and report["conflicts"] == 1
    assert llm.store.read(llm._cache_path("task", 0.0, llm.default_max_tokens).stem)["response"] == "second"
    assert len(list((tmp_path / "shared" / "conflicts").glob("*.json"))) == 1
    assert a.read_text() == "first" and b.read_text() == "second"


def test_unknown_legacy_usage_stays_unknown(tmp_path, monkeypatch):
    llm = client(tmp_path)
    key = llm._legacy_cache_key("task", 0.0, llm.default_max_tokens)
    legacy_run(tmp_path / "runs", "old", key, "legacy response", event=False)
    report = merge_run_caches(tmp_path / "runs", tmp_path / "shared")
    assert report["unknown_usage_imported"] == 1
    monkeypatch.setattr(llm, "_api_generate", lambda *_: pytest.fail("Imported entry should hit"))
    llm.generate("task")
    assert complete_usage(llm.events)["total_tokens"] is None
    assert complete_usage(llm.events)["unknown_usage_events"] == 1


def test_empty_cache_and_wrong_provider_metadata_are_not_imported(tmp_path):
    llm = client(tmp_path)
    key = llm._legacy_cache_key("task", 0.0, llm.default_max_tokens)
    legacy_run(tmp_path / "runs", "empty", key, " ")
    legacy_run(tmp_path / "runs", "wrong", key, "response")
    events = tmp_path / "runs" / "wrong" / "usage_events.jsonl"
    event = json.loads(events.read_text())
    event["base_url"] = "https://another.example/v1"
    events.write_text(json.dumps(event))
    report = merge_run_caches(tmp_path / "runs", tmp_path / "shared")
    assert report["imported"] == 0
    assert report["skipped_empty"] == report["skipped_unverified_provider"] == 1


def test_empty_api_response_is_never_cached(tmp_path, monkeypatch):
    llm = client(tmp_path, empty_response_retries=0)
    monkeypatch.setattr(llm, "_api_generate", lambda *_: "")
    with pytest.raises(EmptyLLMResponseError):
        llm.generate("task")
    assert not llm._cache_path("task", 0.0, llm.default_max_tokens).exists()


def test_corrupt_shared_entry_is_quarantined_and_regenerated(tmp_path, monkeypatch):
    llm = client(tmp_path)
    path = llm._cache_path("task", 0.0, llm.default_max_tokens)
    path.write_text("broken JSON")
    monkeypatch.setattr(llm, "_api_generate", fake_api(llm))
    assert llm.generate("task") == "saved response"
    assert len(list((tmp_path / "shared" / "corrupt").glob("*.json"))) == 1


def test_storage_migration_preserves_generation_fingerprints(tmp_path):
    configuration = run.read_yaml(run.project_path("experiments/candidate_controls/config.yaml"))
    configuration["config_file"] = str(run.project_path("experiments/candidate_controls/config.yaml"))
    source = [{"id": "test", "question": "task"}]
    expected = run.prepare(configuration, tmp_path, source)
    old = {key: value for key, value in expected.items() if key not in ("cache", "statistics")}
    old["input_hashes"] = {key: value for key, value in old["input_hashes"].items() if key != "cache_store"}
    old["input_hashes"].update(run.PRE_SHARED_STORAGE_HASHES)
    (tmp_path / "manifest.json").write_text(json.dumps(old))
    signature = stable_hash({"manifest": old, "id": "test", "question": "task"})
    (tmp_path / "search_results.jsonl").write_text(json.dumps({"id": "test", "status": "complete", "fingerprint": signature}) + "\n")
    migrated = run.prepare(configuration, tmp_path, source)
    assert migrated["generation_manifest"] == old
    assert run.prepare(configuration, tmp_path, source) == migrated

    class NoCalls:
        def set_request_context(self, **kwargs):
            pytest.fail("Completed row must resume without generating")

    run.search_stage(configuration, tmp_path, source, 1, NoCalls(), migrated)
    changed = dict(expected)
    changed["search"] = {**expected["search"], "refine_rounds": 100}
    assert not run.compatible_storage_migration(old, changed)


def test_run_clients_share_cache_but_keep_separate_usage_files(tmp_path):
    configuration = run.read_yaml(run.project_path("experiments/candidate_controls/config.yaml"))
    configuration["cache_dir"] = str(tmp_path / "shared")
    a = run.make_client(configuration, tmp_path / "a")
    b = run.make_client(configuration, tmp_path / "b")
    assert a.cache_dir == b.cache_dir
    assert a.usage_path != b.usage_path


def test_invalid_feedback_response_is_logged_before_cache_invalidation(tmp_path, monkeypatch):
    from experiments.candidate_controls.common import validated_call
    llm = client(tmp_path)
    payload = '{"issues": ["first", "second"], "feedback": "both"}'
    monkeypatch.setattr(llm, "_api_generate", fake_api(llm, payload))
    llm.set_request_context(instance_id="test", pipeline_stage="self_refine_feedback_1")
    with pytest.raises(ValueError):
        validated_call(llm, "review", ("issues", "feedback"), 0.0, 8192,
                       retries=0, max_feedback_issues=1)
    log = llm.usage_path.with_name("validation_errors.jsonl")
    record = json.loads(log.read_text())
    assert record["raw_response"] == payload and record["instance_id"] == "test"
    assert not llm._cache_path("review", 0.0, 8192).exists()
    assert complete_usage(llm.events)["api_total_tokens"] == 12


def test_stable_local_revision_keeps_fixed_rounds_but_reports_cache_replays(tmp_path, monkeypatch):
    configuration = run.read_yaml(run.project_path("experiments/candidate_controls/config.yaml"))
    configuration["search"]["refine_rounds"] = 5
    llm = client(tmp_path)

    def generate(prompt, temperature, max_tokens):
        response = ('{"issues": [], "feedback": ""}'
                    if llm.request_context["pipeline_stage"].startswith("self_refine_feedback_")
                    else '{"answer": "answer", "explanation": "same reasoning"}')
        return fake_api(llm, response)(prompt, temperature, max_tokens)

    monkeypatch.setattr(llm, "_api_generate", generate)
    source = [{"id": "test", "question": "task"}]
    folder = tmp_path / "run"
    folder.mkdir()
    run.search_stage(configuration, folder, source, 1, llm, {"design": "test"})
    state = run.stored_rows(folder / "search_results.jsonl")["test"]
    assert len(state["checkpoints"]) == 6 and state["status"] == "complete"
    assert all(cp["activity"]["unchanged"] for cp in state["checkpoints"][1:])
    usage = complete_usage(llm.events)
    assert usage["logical_calls"] == 11 and usage["api_responses"] == 3
    assert usage["cache_hits"] == 8 and usage["unique_request_keys"] == 3

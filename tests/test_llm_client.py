import json
import urllib.error

import pytest

from src.llm.client import LLMClient


def test_empty_cache_entry_is_invalidated_and_replaced(tmp_path) -> None:
    client = LLMClient(model="unit-model", api_key="key", cache_dir=tmp_path, mock=False)
    cache_path = client._cache_path("prompt", 0.0, 32)
    cache_path.write_text("", encoding="utf-8")
    calls = []

    def fake_generate(prompt: str, temperature: float, max_tokens: int) -> str:
        calls.append((prompt, temperature, max_tokens))
        return "valid response"

    client._api_generate = fake_generate
    assert client.generate("prompt", temperature=0.0, max_tokens=32) == "valid response"
    assert calls == [("prompt", 0.0, 32)]
    assert cache_path.read_text(encoding="utf-8") == "valid response"


def test_default_token_budget_and_empty_response_retry(tmp_path) -> None:
    client = LLMClient(
        model="unit-model",
        api_key="key",
        cache_dir=tmp_path,
        mock=False,
        default_max_tokens=4096,
        empty_response_retries=2,
    )
    calls = []

    def fake_generate(prompt: str, temperature: float, max_tokens: int) -> str:
        calls.append(max_tokens)
        return "" if len(calls) == 1 else "valid response"

    client._api_generate = fake_generate
    assert client.generate("prompt") == "valid response"
    assert calls == [4096, 4096]


def test_token_saturation_is_saved_with_request_context(tmp_path) -> None:
    log_path = tmp_path / "token_saturation.jsonl"
    client = LLMClient(
        model="unit-model",
        api_key="key",
        cache_dir=tmp_path / "cache",
        mock=False,
        saturation_log_path=log_path,
    )
    client.set_request_context(instance_id="example-1", dataset="unit", pipeline_stage="main")
    client._record_token_saturation(
        "Build an evidence plan for R_star.",
        {"finish_reason": "length"},
        {
            "prompt_tokens": 100,
            "completion_tokens": 4096,
            "completion_tokens_details": {"reasoning_tokens": 4000},
        },
        4096,
        has_content=True,
    )

    event = json.loads(log_path.read_text(encoding="utf-8"))
    assert event["instance_id"] == "example-1"
    assert event["request_type"] == "rstar_evidence_plan"
    assert event["max_tokens"] == 4096
    assert event["reasoning_tokens"] == 4000
    assert event["has_visible_content"] is True


def test_empty_api_response_is_not_cached(tmp_path) -> None:
    client = LLMClient(model="unit-model", api_key="key", cache_dir=tmp_path, mock=False)
    cache_path = client._cache_path("prompt", 0.0, 32)

    def fake_generate(prompt: str, temperature: float, max_tokens: int) -> str:
        return ""

    client._api_generate = fake_generate
    with pytest.raises(RuntimeError, match="empty response"):
        client.generate("prompt", temperature=0.0, max_tokens=32)
    assert not cache_path.exists()

def test_transient_transport_failure_is_retried(monkeypatch, tmp_path) -> None:
    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()

    timeouts = []

    def fake_urlopen(_request, timeout):
        timeouts.append(timeout)
        if len(timeouts) == 1:
            raise urllib.error.URLError("temporary")
        return _Response()

    monkeypatch.setattr("src.llm.client.urllib.request.urlopen", fake_urlopen)
    client = LLMClient(model="unit-model", api_key="key", cache_dir=tmp_path, mock=False, request_timeout_seconds=180, transport_retries=1, retry_backoff_seconds=0)
    assert client._api_generate("prompt", 0.0, 32) == "ok"
    assert timeouts == [180.0, 180.0]

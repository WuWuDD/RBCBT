"""Provider-reported API usage and local-cache equivalents for this experiment."""

import json
from pathlib import Path
from typing import Any

from experiments.candidate_controls.cache_store import CacheStore, TOKEN_FIELDS, make_entry, shared_key
from src.llm.client import EmptyLLMResponseError, LLMClient
from src.utils.hashing import stable_hash


class UsageClient(LLMClient):
    def __init__(self, *args: Any, usage_path: str | Path, **kwargs: Any) -> None:
        self.usage_path = Path(usage_path)
        self.events: list[dict[str, Any]] = []
        super().__init__(*args, **kwargs)
        self.store = CacheStore(self.cache_dir)
        self._active: dict[str, Any] = {}
        self._response_usage: dict[str, Any] | None = None

    def _legacy_cache_key(self, prompt: str, temperature: float, max_tokens: int) -> str:
        return LLMClient._cache_path(self, prompt, temperature, max_tokens).stem

    def _cache_path(self, prompt: str, temperature: float, max_tokens: int) -> Path:
        key = shared_key(self._legacy_cache_key(prompt, temperature, max_tokens), self.base_url, self.reasoning_effort)
        return self.store.path(key)

    def _write(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        with self.usage_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def record_validation_error(self, prompt: str, response: str, error: str, attempt: int) -> None:
        path = self.usage_path.with_name("validation_errors.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {**self.request_context, "prompt_hash": stable_hash(prompt), "raw_response": response,
                  "error": error, "attempt": attempt, "model": self.model, "base_url": self.base_url}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int | None = None) -> str:
        limit = self.default_max_tokens if max_tokens is None else max(1, int(max_tokens))
        path = self._cache_path(prompt, temperature, limit)
        key = path.stem
        with self.store.locked(key):
            cached = self.store.read(key)
            if cached:
                self._write({**self.request_context, "kind": "cache_hit", "cache_key": key,
                             "model": self.model, "base_url": self.base_url,
                             **{field: cached["usage"].get(field) for field in TOKEN_FIELDS}})
                return cached["response"]
            self._active = {"cache_key": key, "temperature": temperature, "max_tokens": limit}
            try:
                for attempt in range(self.empty_response_retries + 1):
                    self._response_usage = None
                    try:
                        result = self._mock_generate(prompt) if self.mock else self._api_generate(prompt, temperature, limit)
                        if not result.strip():
                            raise EmptyLLMResponseError("LLM returned an empty response.")
                    except EmptyLLMResponseError:
                        if attempt == self.empty_response_retries:
                            raise
                        continue
                    entry = make_entry(key, self._legacy_cache_key(prompt, temperature, limit), result,
                                       self.model, self.base_url, self.reasoning_effort, self._response_usage)
                    self.store.write(entry)
                    return result
            finally:
                self._active = {}
        raise EmptyLLMResponseError("LLM returned an empty response.")

    def invalidate_cache(self, prompt: str, temperature: float = 0.0, max_tokens: int | None = None) -> None:
        limit = self.default_max_tokens if max_tokens is None else max(1, int(max_tokens))
        path = self._cache_path(prompt, temperature, limit)
        with self.store.locked(path.stem):
            path.unlink(missing_ok=True)

    def _record_token_saturation(self, prompt: str, choice: dict[str, Any], usage: dict[str, Any],
                                 max_tokens: int, has_content: bool) -> None:
        super()._record_token_saturation(prompt, choice, usage, max_tokens, has_content)
        details = usage.get("completion_tokens_details") or {}
        event = {**self.request_context, **self._active, "kind": "api_response", "model": self.model,
                 "base_url": self.base_url, "finish_reason": choice.get("finish_reason"), "has_text": has_content,
                 "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                 "total_tokens": usage.get("total_tokens"), "reasoning_tokens": details.get("reasoning_tokens")}
        self._write(event)
        if has_content:
            self._response_usage = event

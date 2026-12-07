"""Persistence, measured API calls, and paired statistics for reviewer studies."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import random
import re
import statistics
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.llm.client import EmptyLLMResponseError, LLMClient
from src.llm.prompts import PromptLibrary
from src.utils.io import read_yaml

ROOT = Path(__file__).resolve().parents[1]
DIMS = ("clarity", "completeness", "coherence", "faithfulness")


def path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def rows(file):
    file = Path(file)
    return [json.loads(line) for line in file.read_text().splitlines() if line.strip()] if file.exists() else []


def save(file, value):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=file.parent, encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(file)


def save_rows(file, values):
    file = Path(file)
    with tempfile.NamedTemporaryFile("w", dir=file.parent, encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            for value in values:
                handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(file)


def append(file, value):
    with Path(file).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")


@contextlib.contextmanager
def run_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is already using {folder}") from None
        yield


def run_folder(settings, name):
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("--run-name must be a single directory name")
    return path(settings["output_root"]) / name


def source_pool(settings):
    source = rows(path(settings["source_results"]))
    eligible = [row for row in source if row.get("statistics_eligible") is True]
    size = int(settings.get("source_size", 200))
    if len(eligible) < size:
        raise ValueError(f"Expected {size} eligible source records, found {len(eligible)}")
    eligible = eligible[:size]
    if len({row["id"] for row in eligible}) != size:
        raise ValueError("Duplicate source IDs")
    for row in eligible:
        if (row.get("execution") or {}).get("success") is not True:
            raise ValueError(f"Non-executable source record: {row['id']}")
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ("question", "R_A", "R_star")):
            raise ValueError(f"Missing source task or explanation: {row['id']}")
        optimizer = row.get("predicate_distillation_artifacts") or {}
        if optimizer.get("status") not in (None, "complete"):
            raise ValueError(f"Incomplete source predicate optimization: {row['id']}")
    return eligible


def ensure_no_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in {"api_key", "access_token", "authorization"} and item:
                raise ValueError("Use environment-variable names, not literal API keys, in configuration")
            ensure_no_keys(item)
    elif isinstance(value, list):
        for item in value:
            ensure_no_keys(item)


def freeze(folder, settings, source, files):
    ensure_no_keys(settings)
    fingerprints = {str(file): hashlib.sha256(Path(file).read_bytes()).hexdigest() for file in files}
    manifest = {"settings": settings, "source_ids": [row["id"] for row in source],
                "source_hash": digest(source), "file_hashes": fingerprints}
    file = folder / "manifest.json"
    if file.exists() and json.loads(file.read_text()) != manifest:
        raise ValueError("Inputs, model, prompts, or implementation changed; use a new --run-name")
    if not file.exists():
        save(file, manifest)
        save_rows(folder / "source_snapshot.jsonl", source)
        save(folder / "environment.json", {"python": sys.version, "platform": platform.platform(),
             "machine": platform.machine(), "logical_cpu_count": os.cpu_count(),
             "measurement_host": "Local orchestration only; inference runs at the configured API endpoint"})
    return manifest


def implementation_files(module):
    return [Path(__file__), *sorted((ROOT / "src").rglob("*.py")),
            *sorted(Path(module).parent.glob("*.py"))]


def safe_error(exc, key=None):
    text = str(exc)
    if key:
        text = text.replace(key, "[REDACTED]")
    return re.sub(r"sk-[A-Za-z0-9_-]{12,}", "[REDACTED]", text)


class MeasuredClient(LLMClient):
    """No local response cache: every generate call measures real API activity."""

    def __init__(self, config, folder):
        self.folder = Path(folder)
        self.events = []
        self.prompt_tags = {}
        self.active = {}
        key = os.getenv(config.get("api_key_env", "OPENAI_API_KEY"))
        if not key:
            raise ValueError(f"Missing environment variable {config.get('api_key_env', 'OPENAI_API_KEY')}")
        if not config.get("model") or not config.get("base_url"):
            raise ValueError("Set an explicit model and OpenAI-compatible base_url")
        super().__init__(model=config["model"], base_url=config["base_url"], api_key=key,
                         cache_dir=self.folder, mock=False, default_max_tokens=int(config.get("max_tokens", 8192)),
                         empty_response_retries=int(config.get("empty_response_retries", 1)),
                         transport_retries=int(config.get("transport_retries", 2)),
                         request_timeout_seconds=float(config.get("request_timeout_seconds", 180)),
                         retry_backoff_seconds=float(config.get("retry_backoff_seconds", 1)),
                         reasoning_effort=config.get("reasoning_effort"))
        self.default_temperature = float(config.get("temperature", 0))

    def set_request_context(self, **context):
        for key, value in context.items():
            if value is None:
                self.request_context.pop(key, None)
            else:
                self.request_context[key] = str(value)

    def emit(self, event):
        event = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                 **self.request_context, **self.active, **event}
        self.events.append(event)
        append(self.folder / "api_events.jsonl", event)

    def _record_token_saturation(self, prompt, choice, usage, max_tokens, has_content):
        details = usage.get("completion_tokens_details") or {}
        input_details = usage.get("prompt_tokens_details") or {}
        self.emit({"kind": "api_response", "prompt": prompt,
                   "response": (choice.get("message") or {}).get("content"),
                   "finish_reason": choice.get("finish_reason"), "has_text": has_content,
                   "prompt_tokens": usage.get("prompt_tokens"),
                   "completion_tokens": usage.get("completion_tokens"),
                   "total_tokens": usage.get("total_tokens"),
                   "reasoning_tokens": details.get("reasoning_tokens"),
                   "provider_cached_input_tokens": input_details.get("cached_tokens"),
                   "model": self.model, "base_url": self.base_url, "max_tokens": max_tokens})

    def _wait_before_retry(self, attempt, reason):
        self.emit({"kind": "transport_retry", "retry": attempt + 1, "reason": reason})
        super()._wait_before_retry(attempt, reason)

    def generate(self, prompt, temperature=None, max_tokens=None):
        limit = self.default_max_tokens if max_tokens is None else int(max_tokens)
        temperature = self.default_temperature if temperature is None else float(temperature)
        self.active = {"request_id": digest([time.time_ns(), prompt]),
                       "stage": self.prompt_tags.get(digest(prompt), self.request_context.get("stage", "other")),
                       "requested_temperature": temperature,
                       "sent_parameters": {key: value for key, value in self._chat_payload(prompt, temperature, limit).items()
                                           if key != "messages"}}
        started = time.perf_counter()
        status = "failed"
        self.emit({"kind": "request_start", "prompt_hash": digest(prompt)})
        try:
            for attempt in range(self.empty_response_retries + 1):
                try:
                    self.emit({"kind": "api_attempt", "empty_retry_index": attempt})
                    response = self._api_generate(prompt, temperature, limit)
                    if not response.strip():
                        raise EmptyLLMResponseError("No text")
                    status = "complete"
                    return response
                except EmptyLLMResponseError:
                    if attempt == self.empty_response_retries:
                        raise
            raise AssertionError("unreachable")
        except Exception as exc:
            self.emit({"kind": "request_error", "error": safe_error(exc, self.api_key)})
            raise
        finally:
            self.emit({"kind": "logical_call", "status": status,
                       "seconds": time.perf_counter() - started, "local_cache_hit": False})
            self.active = {}

    def invalidate_cache(self, *args, **kwargs):
        pass


class TaggedPrompts(PromptLibrary):
    def __init__(self, file, client, overlay_paths=None):
        super().__init__(file, overlay_paths=overlay_paths)
        self.client = client

    def format(self, name, **kwargs):
        text = super().format(name, **kwargs)
        self.client.prompt_tags[digest(text)] = name
        return text


def usage(events):
    responses = [event for event in events if event.get("kind") == "api_response"]
    result = {"api_responses": len(responses),
              "api_attempts": sum(event.get("kind") in {"api_attempt", "transport_retry"} for event in events),
              "logical_calls": sum(event.get("kind") == "logical_call" for event in events),
              "transport_retries": sum(event.get("kind") == "transport_retry" for event in events),
              "request_errors": sum(event.get("kind") == "request_error" for event in events),
              "truncated_responses": sum(event.get("finish_reason") == "length" for event in responses),
              "request_seconds": sum(event.get("seconds", 0) for event in events if event.get("kind") == "logical_call")}
    started = {event.get("request_id") for event in events if event.get("kind") == "request_start"}
    ended = {event.get("request_id") for event in events if event.get("kind") == "logical_call"}
    result["unfinished_request_ids"] = sorted(started - ended)
    result["unreported_transport_usage_possible"] = bool(
        result["request_errors"] or result["transport_retries"] or result["unfinished_request_ids"])
    for field in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens", "provider_cached_input_tokens"):
        values = [event.get(field) for event in responses]
        known = [value for value in values if isinstance(value, int) and not isinstance(value, bool) and value >= 0]
        result[field] = sum(known) if values and len(known) == len(values) else None
        result[field + "_known_sum"] = sum(known)
        result[field + "_missing_responses"] = len(values) - len(known)
    return result


def distribution(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None}
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p90": values[max(0, math.ceil(.9 * len(values)) - 1)]}


def paired(differences, config):
    if not differences:
        return {"n": 0, "mean_delta": None, "ci95": [None, None], "p": None, "wins": 0, "ties": 0, "losses": 0}
    rng = random.Random(int(config.get("seed", 2026)))
    boot = sorted(statistics.mean(rng.choices(differences, k=len(differences)))
                  for _ in range(int(config.get("bootstrap_samples", 2000))))
    observed = statistics.mean(differences)
    repetitions = int(config.get("permutation_samples", 5000))
    extreme = sum(abs(statistics.mean(value if rng.random() < .5 else -value for value in differences))
                  >= abs(observed) for _ in range(repetitions))
    return {"n": len(differences), "mean_delta": observed,
            "ci95": [boot[int(.025 * (len(boot) - 1))], boot[int(.975 * (len(boot) - 1))]],
            "p": (extreme + 1) / (repetitions + 1),
            "wins": sum(value > 1e-9 for value in differences),
            "ties": sum(abs(value) <= 1e-9 for value in differences),
            "losses": sum(value < -1e-9 for value in differences)}


def number(value, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"


def latex(value):
    return str(value).translate(str.maketrans({"\\": r"\textbackslash{}", "_": r"\_",
        "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}"}))

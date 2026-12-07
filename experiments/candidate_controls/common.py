"""Local persistence, response validation, evaluation, and usage utilities."""

from __future__ import annotations

import json
import math
import random
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any

from src.evaluation.explanation_length import word_count
from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.utils.hashing import stable_hash
from src.utils.io import read_jsonl


ROOT = Path(__file__).resolve().parents[2]
DIMENSIONS = ("clarity", "completeness", "coherence", "faithfulness")


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def source_rows(settings: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [row for row in read_jsonl(project_path(settings["source_results"]))
            if row.get("statistics_eligible") is True][:int(settings["source_size"])]
    if len(rows) != int(settings["source_size"]):
        raise ValueError("Frozen source has fewer eligible rows than source_size")
    if len({str(row["id"]) for row in rows}) != len(rows):
        raise ValueError("Frozen source contains duplicate IDs")
    for row in rows:
        if not str(row.get("question") or "").strip() or not str(row.get("R_star") or "").strip():
            raise ValueError(f"Missing task or frozen R*: {row['id']}")
        if word_count(row[settings["length_reference"]]) < 1:
            raise ValueError(f"Length reference is empty: {row['id']}")
    return rows


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def stored_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {str(row["id"]): row for row in read_jsonl(path)} if path.exists() else {}


def persist(path: Path, ordered_ids: list[str], records: dict[str, dict[str, Any]]) -> None:
    save_jsonl(path, [records[row_id] for row_id in ordered_ids if row_id in records])


def parse_object(text: str, fields: tuple[str, ...], max_feedback_issues: int | None = None) -> dict[str, Any]:
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON object")
    for field in fields:
        # A no-issue review need not invent feedback; retain the actual response.
        if field == "feedback" and "issues" in fields and raw.get("issues") == []:
            if field not in raw or (isinstance(raw[field], str) and not raw[field].strip()):
                continue
        if field not in raw or (isinstance(raw[field], str) and not raw[field].strip()):
            raise ValueError(f"Missing or empty JSON field: {field}")
    if "issues" in fields and (not isinstance(raw["issues"], list)
                               or not all(isinstance(value, str) and value.strip() for value in raw["issues"])):
        raise ValueError("Feedback issues must be a string list")
    if "issues" in fields and max_feedback_issues is not None and len(raw["issues"]) > max_feedback_issues:
        raise ValueError(f"Feedback contains more than {max_feedback_issues} issues")
    for field in ("answer", "explanation", "advice", "feedback"):
        if field in fields and field in raw and not isinstance(raw[field], str):
            raise ValueError(f"{field} must be a string")
    return raw


def validated_call(llm: LLMClient, prompt: str, fields: tuple[str, ...], temperature: float,
                   max_tokens: int, retries: int = 1, max_feedback_issues: int | None = None) -> dict[str, Any]:
    for attempt in range(retries + 1):
        raw = llm.generate(prompt, temperature=temperature, max_tokens=max_tokens)
        try:
            return parse_object(raw, fields, max_feedback_issues=max_feedback_issues)
        except (json.JSONDecodeError, ValueError) as exc:
            recorder = getattr(llm, "record_validation_error", None)
            if recorder:
                recorder(prompt, raw, str(exc), attempt + 1)
            llm.invalidate_cache(prompt, temperature=temperature, max_tokens=max_tokens)
            if attempt == retries:
                raise
    raise AssertionError("unreachable")


def complete_usage(events: list[dict[str, Any]]) -> dict[str, Any]:
    responses = [event for event in events if event.get("kind") == "api_response"]
    known = lambda value: isinstance(value, int) and not isinstance(value, bool)
    known_api = [event for event in responses if known(event.get("total_tokens"))]
    values = [event.get("total_tokens") for event in events]
    cached = [event.get("total_tokens") for event in events if event.get("kind") == "cache_hit"]
    result = {
        "logical_calls": len(events), "api_responses": len(responses),
        "cache_hits": sum(event.get("kind") == "cache_hit" for event in events),
        "api_total_tokens": sum(event["total_tokens"] for event in known_api),
        "api_prompt_tokens": sum(event.get("prompt_tokens") or 0 for event in known_api),
        "api_completion_tokens": sum(event.get("completion_tokens") or 0 for event in known_api),
        "api_reasoning_tokens": sum(event.get("reasoning_tokens") or 0 for event in known_api),
        "unknown_api_usage": len(responses) - len(known_api),
        "total_tokens": sum(values) if values and all(known(value) for value in values) else None,
        "cache_equivalent_tokens": sum(cached) if all(known(value) for value in cached) else None,
        "unknown_usage_events": sum(not known(value) for value in values),
        "unique_request_keys": (len({event["cache_key"] for event in events})
                                if events and all(isinstance(event.get("cache_key"), str) for event in events)
                                else None),
    }
    for name in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
        values = [event.get(name) for event in events]
        result[name] = sum(values) if values and all(known(value) for value in values) else None
    return result


def strict_paired_judge(question: str, explanations: dict[str, str], llm: LLMClient,
                        prompts: PromptLibrary, config: dict[str, Any], row_id: str) -> dict[str, Any]:
    repeats = max(1, int(config.get("random_order_repeats", 1)))
    retries = max(0, int(config.get("parse_retries", 1)))
    passes = []
    scores_by_label: dict[str, list[dict[str, float]]] = {label: [] for label in explanations}
    for pass_index in range(repeats):
        order = list(explanations)
        random.Random(stable_hash({"seed": config.get("random_order_seed", 2026),
                                   "id": row_id, "pass": pass_index})).shuffle(order)
        anonymous = {f"Explanation {index}": label for index, label in enumerate(order, 1)}
        blocks = "\n\n".join(f"[{anon}]\n{explanations[label]}" for anon, label in anonymous.items())
        prompt = prompts.format("llm_judge", question=question, explanations=blocks)
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            raw_text = None
            try:
                raw_text = llm.generate(prompt, temperature=0.0)
                payload = json.loads(raw_text)
                raw_scores = payload.get("scores") if isinstance(payload, dict) else None
                if not isinstance(raw_scores, dict) or set(raw_scores) != set(anonymous):
                    raise ValueError("Judge scores must contain exactly the anonymous labels")
                valid = {}
                for anon, label in anonymous.items():
                    candidate = raw_scores[anon]
                    if not isinstance(candidate, dict) or any(dim not in candidate for dim in DIMENSIONS):
                        raise ValueError(f"Judge scores missing dimensions for {anon}")
                    values = {dim: candidate[dim] for dim in DIMENSIONS}
                    if any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(value) or not 0 <= value <= 100 for value in values.values()):
                        raise ValueError(f"Judge scores out of range for {anon}")
                    valid[label] = {dim: float(value) for dim, value in values.items()}
                for label, values in valid.items():
                    scores_by_label[label].append(values)
                passes.append({"anonymous_order": anonymous, "raw_response": raw_text})
                break
            except Exception as exc:
                last_error = exc
                recorder = getattr(llm, "record_validation_error", None)
                if recorder and raw_text is not None:
                    recorder(prompt, raw_text, f"Judge pass {pass_index}: {exc}", attempt + 1)
                llm.invalidate_cache(prompt, temperature=0.0)
        else:
            raise RuntimeError(f"Judge pass {pass_index} failed: {last_error}")
    scores = {}
    for label, items in scores_by_label.items():
        values = {dim: mean(item[dim] for item in items) for dim in DIMENSIONS}
        values["overall"] = mean(values.values())
        scores[label] = values
    return {"scores": scores, "passes": passes}


def paired_summary(deltas: list[float], bootstrap_samples: int, permutation_samples: int, seed: int) -> dict[str, Any]:
    if not deltas:
        return {"n": 0, "mean_delta": None, "bootstrap_95_ci": [None, None],
                "paired_randomization_p": None, "wins": 0, "ties": 0, "losses": 0}
    rng = random.Random(seed)
    observed = mean(deltas)
    boot = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(bootstrap_samples))
    extreme = 0
    for _ in range(permutation_samples):
        randomized = mean(value if rng.random() < 0.5 else -value for value in deltas)
        extreme += abs(randomized) >= abs(observed)
    return {"n": len(deltas), "mean_delta": observed,
            "bootstrap_95_ci": [boot[int(0.025 * (len(boot) - 1))], boot[int(0.975 * (len(boot) - 1))]],
            "paired_randomization_p": (extreme + 1) / (permutation_samples + 1),
            "wins": sum(value > 1e-12 for value in deltas),
            "ties": sum(abs(value) <= 1e-12 for value in deltas),
            "losses": sum(value < -1e-12 for value in deltas)}

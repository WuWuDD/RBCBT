import json
from collections import deque
from dataclasses import replace
from typing import Any

from src.codegen.executor import ExecutionResult
from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary

from .predicate import Predicate
from .trace_extractor import TraceExtractor


class PredicateDistillationError(RuntimeError):
    """P_ess could not be constructed as a validated semantic proof graph."""


def distill_predicates(
    raw_predicates: list[Predicate],
    execution_result: ExecutionResult,
    code: str = "",
    question: str = "",
    llm: LLMClient | None = None,
    prompts: PromptLibrary | None = None,
    max_retries: int = 0,
    strategy: str = "one_shot",
    strategy_config: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
) -> list[Predicate]:
    if not raw_predicates:
        raise PredicateDistillationError("P_raw is empty.")

    sliced = _answer_slice_predicates(raw_predicates, code)
    merged = _merge_runtime_evidence(sliced, raw_predicates)
    if not merged:
        raise PredicateDistillationError("The answer dependency slice is empty.")

    normalized_strategy = str(strategy or "one_shot").strip().lower()
    if normalized_strategy == "set_level_best_of_k":
        if llm is None or prompts is None:
            raise PredicateDistillationError("Set-level P_ess optimization requires an LLM and prompt library.")
        from .set_level_optimizer import optimize_predicate_sets

        return optimize_predicate_sets(
            merged,
            question,
            llm,
            prompts,
            config=strategy_config,
            max_retries=max_retries,
            artifacts=artifacts,
        )
    if normalized_strategy != "one_shot":
        raise PredicateDistillationError(f"Unknown predicate distillation strategy: {strategy!r}.")

    if llm is not None and prompts is not None:
        return _llm_semantic_distill(merged, question, llm, prompts, max_retries=max_retries)

    # Deterministic construction is reserved for parser/unit use where no LLM is
    # configured. Production runs never fall back here after an LLM failure.
    distilled = _deterministic_semantic_distill(merged)
    _validate_semantic_graph(distilled)
    return distilled


def _answer_slice_predicates(raw_predicates: list[Predicate], code: str) -> list[Predicate]:
    if code:
        trace = TraceExtractor().extract(code, raw_predicates)
        relevant_ids = set(trace.relevant_predicate_ids)
        relevant_variables = set(trace.relevant_variables)
    else:
        relevant_ids = {predicate.id for predicate in raw_predicates}
        relevant_variables = {
            str((predicate.metadata or {}).get("target"))
            for predicate in raw_predicates
            if (predicate.metadata or {}).get("target")
        }

    candidates = []
    for predicate in raw_predicates:
        target = str((predicate.metadata or {}).get("target") or "")
        variables = set(str(value) for value in (predicate.variables or []))
        if (
            predicate.id in relevant_ids
            or predicate.type == "answer"
            or target in relevant_variables
            or bool(variables.intersection(relevant_variables))
        ):
            candidates.append(predicate)

    grouped: dict[tuple[str, int | None], list[Predicate]] = {}
    ungrouped: list[Predicate] = []
    for predicate in candidates:
        key = _predicate_step_key(predicate)
        if predicate.source == "ast" and key is not None:
            grouped.setdefault(key, []).append(predicate)
        elif predicate.source == "ast" and predicate.type not in {"assign", "dependency"}:
            ungrouped.append(predicate)

    selected = [max(items, key=_semantic_host_rank) for items in grouped.values()]
    selected.extend(ungrouped)

    ast_keys = {_predicate_step_key(predicate) for predicate in selected if predicate.source == "ast"}
    for predicate in candidates:
        if predicate.source != "execution":
            continue
        key = _predicate_step_key(predicate)
        if key not in ast_keys:
            selected.append(predicate)

    return _deduplicate_predicates(selected)


def _llm_semantic_distill(
    candidates: list[Predicate],
    question: str,
    llm: LLMClient,
    prompts: PromptLibrary,
    max_retries: int = 0,
    strict_source_ids: bool = False,
) -> list[Predicate]:
    original_prompt = prompts.format(
        "predicate_distillation",
        question=question,
        predicates=_format_predicates(candidates),
        predicate_ids=json.dumps([predicate.id for predicate in candidates], ensure_ascii=False),
    )
    prompt = original_prompt
    for attempt in range(max(0, int(max_retries)) + 1):
        try:
            predicates = _llm_semantic_distill_once(
                candidates,
                question,
                llm,
                prompts,
                prompt,
                strict_source_ids=strict_source_ids,
            )
            _validate_semantic_graph(predicates)
            return predicates
        except PredicateDistillationError as exc:
            if hasattr(llm, "invalidate_cache"):
                llm.invalidate_cache(prompt)
            if attempt >= max_retries:
                raise
            prompt = prompts.format(
                "predicate_distillation_repair",
                original_prompt=original_prompt,
                validation_error=str(exc),
            )


def _llm_semantic_distill_once(
    candidates: list[Predicate],
    question: str,
    llm: LLMClient,
    prompts: PromptLibrary,
    request_prompt: str | None = None,
    strict_source_ids: bool = False,
) -> list[Predicate]:
    prompt = request_prompt or prompts.format(
        "predicate_distillation",
        question=question,
        predicates=_format_predicates(candidates),
        predicate_ids=json.dumps([predicate.id for predicate in candidates], ensure_ascii=False),
    )
    try:
        response = llm.generate(prompt)
    except Exception as exc:
        raise PredicateDistillationError(f"Semantic P_ess request failed: {exc}") from exc
    parsed = _parse_json_object(response)
    if parsed is None:
        raise PredicateDistillationError("Semantic P_ess response is not valid JSON.")

    if not isinstance(parsed, dict) or not isinstance(parsed.get("semantic_predicates"), list):
        raise PredicateDistillationError("Semantic P_ess response must contain semantic_predicates.")

    by_id = {predicate.id: predicate for predicate in candidates}
    valid_source_ids = set(by_id)
    items = parsed["semantic_predicates"]
    if strict_source_ids:
        unknown_omitted = _unknown_source_ids(parsed.get("omitted_source_ids"), valid_source_ids)
        if unknown_omitted:
            raise PredicateDistillationError(
                f"Semantic P_ess omitted_source_ids contain ids outside P_raw: {unknown_omitted}."
            )
    omitted = _normalized_source_ids(parsed.get("omitted_source_ids"), valid_source_ids)
    records: list[dict[str, Any]] = []
    used_source_ids: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            raise PredicateDistillationError("Every semantic predicate must be an object.")
        if strict_source_ids:
            unknown = sorted(
                set(_unknown_source_ids(item.get("source_ids"), valid_source_ids))
                | set(_unknown_source_ids(item.get("depends_on_source_ids"), valid_source_ids))
            )
            if unknown:
                raise PredicateDistillationError(
                    f"Semantic predicate uses source ids outside P_raw: {unknown}."
                )
        source_ids = _normalized_source_ids(item.get("source_ids"), valid_source_ids)
        claim = str(item.get("claim") or "").strip()
        if not source_ids or not claim:
            raise PredicateDistillationError("Every semantic predicate needs source_ids and a non-empty claim.")
        used_source_ids.extend(source_ids)
        records.append(
            {
                "source_ids": source_ids,
                "claim": claim,
                "depends_on_source_ids": _normalized_source_ids(
                    item.get("depends_on_source_ids"), set(by_id)
                ),
                "role": _normalized_role(item.get("role")),
            }
        )

    accounted = used_source_ids + omitted
    duplicates = sorted({source_id for source_id in accounted if accounted.count(source_id) > 1})
    missing = sorted(set(by_id).difference(accounted))
    if duplicates or missing:
        raise PredicateDistillationError(
            f"P_ess source accounting failed; duplicate={duplicates}, missing={missing}."
        )

    predicates = _records_to_semantic_predicates(records, by_id)
    if not predicates:
        raise PredicateDistillationError("Semantic P_ess contains no predicates.")
    return predicates


def _deterministic_semantic_distill(candidates: list[Predicate]) -> list[Predicate]:
    records = []
    for predicate in candidates:
        records.append(
            {
                "source_ids": [predicate.id],
                "claim": predicate.content,
                "depends_on_source_ids": [],
                "role": "answer" if predicate.type == "answer" else (
                    "premise" if predicate.type in {"constant", "runtime_value"} else "bridge"
                ),
            }
        )
    return _records_to_semantic_predicates(records, {predicate.id: predicate for predicate in candidates})


def _records_to_semantic_predicates(
    records: list[dict[str, Any]],
    by_source_id: dict[str, Predicate],
) -> list[Predicate]:
    semantic_ids = [f"e{index:04d}" for index in range(1, len(records) + 1)]
    source_to_semantic: dict[str, str] = {}
    for semantic_id, record in zip(semantic_ids, records):
        for source_id in record["source_ids"]:
            source_to_semantic[source_id] = semantic_id

    target_to_semantic: dict[str, str] = {}
    for semantic_id, record in zip(semantic_ids, records):
        for source_id in record["source_ids"]:
            target = str((by_source_id[source_id].metadata or {}).get("target") or "")
            if target:
                target_to_semantic[target] = semantic_id

    predicates: list[Predicate] = []
    for semantic_id, record in zip(semantic_ids, records):
        source_predicates = [by_source_id[source_id] for source_id in record["source_ids"]]
        parents = []
        for source_id in record["depends_on_source_ids"]:
            parent = source_to_semantic.get(source_id)
            if parent and parent != semantic_id:
                parents.append(parent)
        for source_predicate in source_predicates:
            for dependency in source_predicate.depends_on or []:
                parent = target_to_semantic.get(str(dependency))
                if parent and parent != semantic_id:
                    parents.append(parent)

        role = record["role"]
        if any(predicate.type == "answer" for predicate in source_predicates):
            role = "answer"
        execution_values = _execution_values(source_predicates)
        targets = list(
            dict.fromkeys(
                str((predicate.metadata or {}).get("target") or "")
                for predicate in source_predicates
                if (predicate.metadata or {}).get("target")
            )
        )
        line_numbers = [predicate.line_no for predicate in source_predicates if predicate.line_no is not None]
        metadata: dict[str, Any] = {
            "semantic_role": role,
            "provenance_ids": list(record["source_ids"]),
            "source_types": list(dict.fromkeys(predicate.type for predicate in source_predicates)),
            "targets": targets,
        }
        if len(targets) == 1:
            metadata["target"] = targets[0]
        if execution_values:
            metadata["execution_value"] = execution_values[-1]
            metadata["execution_values"] = execution_values
        predicates.append(
            Predicate(
                id=semantic_id,
                type="answer" if role == "answer" else f"semantic_{role}",
                content=record["claim"],
                source="distilled",
                line_no=min(line_numbers) if line_numbers else None,
                variables=targets,
                depends_on=list(dict.fromkeys(parents)),
                metadata=metadata,
            )
        )

    _attach_answer_distances(predicates)
    return predicates


def _attach_answer_distances(predicates: list[Predicate]) -> None:
    by_id = {predicate.id: predicate for predicate in predicates}
    answers = [predicate.id for predicate in predicates if predicate.type == "answer"]
    distances: dict[str, int] = {predicate_id: 0 for predicate_id in answers}
    queue: deque[str] = deque(answers)
    while queue:
        predicate_id = queue.popleft()
        for parent_id in by_id[predicate_id].depends_on or []:
            if parent_id not in by_id:
                continue
            distance = distances[predicate_id] + 1
            if parent_id not in distances or distance < distances[parent_id]:
                distances[parent_id] = distance
                queue.append(parent_id)
    for predicate in predicates:
        metadata = dict(predicate.metadata or {})
        metadata["on_answer_path"] = predicate.id in distances
        metadata["answer_distance"] = distances.get(predicate.id)
        if predicate.type == "answer":
            metadata["code_role_hint"] = "answer"
        elif predicate.id in distances and predicate.depends_on:
            metadata["code_role_hint"] = "core_bridge"
        elif predicate.id in distances:
            metadata["code_role_hint"] = "supporting_fact"
        else:
            metadata["code_role_hint"] = "auxiliary"
        predicate.metadata = metadata


def _validate_semantic_graph(predicates: list[Predicate]) -> None:
    ids = [predicate.id for predicate in predicates]
    if len(ids) != len(set(ids)):
        raise PredicateDistillationError("Semantic P_ess ids are not unique.")
    valid_ids = set(ids)
    answer_count = sum(predicate.type == "answer" for predicate in predicates)
    if answer_count != 1:
        raise PredicateDistillationError(
            f"Semantic P_ess must contain exactly one answer predicate; found {answer_count}."
        )
    for predicate in predicates:
        unknown = set(predicate.depends_on or []).difference(valid_ids)
        if unknown:
            raise PredicateDistillationError(
                f"Predicate {predicate.id} has unknown semantic dependencies: {sorted(unknown)}."
            )


def _format_predicates(predicates: list[Predicate]) -> str:
    lines = []
    for predicate in sorted(predicates, key=lambda item: (item.line_no is None, item.line_no or 0, item.id)):
        metadata = predicate.metadata or {}
        variables = json.dumps(predicate.variables or [], ensure_ascii=False)
        depends_on = json.dumps(predicate.depends_on or [], ensure_ascii=False)
        execution_value = metadata.get("execution_value", metadata.get("value"))
        lines.append(
            f"- id={predicate.id}; type={predicate.type}; source={predicate.source}; line={predicate.line_no}; "
            f"target={metadata.get('target', '')}; variables={variables}; depends_on={depends_on}; "
            f"execution_value={json.dumps(execution_value, ensure_ascii=False, default=str)}; "
            f"content={predicate.content}"
        )
    return "\n".join(lines)


def _merge_runtime_evidence(
    sliced_predicates: list[Predicate],
    raw_predicates: list[Predicate],
) -> list[Predicate]:
    """Promote an AST host for selected runtime rows and attach observed values."""
    raw_ast_by_step: dict[tuple[str, int | None], list[Predicate]] = {}
    runtime_by_step: dict[tuple[str, int | None], list[Predicate]] = {}
    for predicate in raw_predicates:
        key = _predicate_step_key(predicate)
        if key is None:
            continue
        if predicate.source == "ast":
            raw_ast_by_step.setdefault(key, []).append(predicate)
        elif predicate.source == "execution":
            runtime_by_step.setdefault(key, []).append(predicate)

    selected_keys = {
        key
        for predicate in sliced_predicates
        if (key := _predicate_step_key(predicate)) is not None
    }
    hosts = {
        key: max(raw_ast_by_step[key], key=_semantic_host_rank)
        for key in selected_keys
        if key in raw_ast_by_step
    }

    merged: list[Predicate] = []
    emitted_hosts: set[str] = set()
    for predicate in sliced_predicates:
        key = _predicate_step_key(predicate)
        host = hosts.get(key) if key is not None else None
        if host is not None:
            if host.id in emitted_hosts:
                continue
            observations = runtime_by_step.get(key, [])
            merged.append(_with_runtime_metadata(host, observations) if observations else host)
            emitted_hosts.add(host.id)
            continue
        merged.append(predicate)
    return _deduplicate_predicates(merged)


def _predicate_step_key(predicate: Predicate) -> tuple[str, int | None] | None:
    target = str((predicate.metadata or {}).get("target") or "").strip()
    if not target or predicate.line_no is None:
        return None
    return target, predicate.line_no


def _semantic_host_rank(predicate: Predicate) -> tuple[int, int, int]:
    priority = {
        "answer": 10,
        "function_call": 9,
        "operation": 8,
        "comparison": 7,
        "condition": 7,
        "constant": 6,
        "loop": 5,
        "assign": 4,
        "dependency": 1,
    }
    numeric_id = int(predicate.id[1:]) if predicate.id.startswith("p") and predicate.id[1:].isdigit() else 0
    return priority.get(predicate.type, 0), int(bool(predicate.depends_on)), -numeric_id


def _with_runtime_metadata(predicate: Predicate, observations: list[Predicate]) -> Predicate:
    ordered = sorted(observations, key=lambda item: int((item.metadata or {}).get("event_index", -1)))
    latest = ordered[-1]
    metadata: dict[str, Any] = dict(predicate.metadata or {})
    metadata.update(
        {
            "execution_value": (latest.metadata or {}).get("value"),
            "execution_event": (latest.metadata or {}).get("event"),
            "execution_event_index": (latest.metadata or {}).get("event_index"),
            "execution_predicate_id": latest.id,
        }
    )
    if len(ordered) > 1:
        metadata["execution_observations"] = [
            {
                "predicate_id": item.id,
                "value": (item.metadata or {}).get("value"),
                "event": (item.metadata or {}).get("event"),
                "event_index": (item.metadata or {}).get("event_index"),
            }
            for item in ordered
        ]
    return replace(predicate, metadata=metadata)


def _execution_values(predicates: list[Predicate]) -> list[Any]:
    values = []
    for predicate in predicates:
        metadata = predicate.metadata or {}
        if "execution_value" in metadata:
            values.append(metadata["execution_value"])
        elif predicate.source == "execution" and "value" in metadata:
            values.append(metadata["value"])
    return values


def _normalized_source_ids(values: Any, valid_ids: set[str]) -> list[str]:
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(str(value) for value in values if str(value) in valid_ids))


def _unknown_source_ids(values: Any, valid_ids: set[str]) -> list[str]:
    if not isinstance(values, list):
        return []
    return sorted({str(value) for value in values if str(value) not in valid_ids})


def _normalized_role(value: Any) -> str:
    role = str(value or "bridge").strip().lower()
    return role if role in {"premise", "bridge", "answer"} else "bridge"


def _parse_json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _deduplicate_predicates(predicates: list[Predicate]) -> list[Predicate]:
    ordered = sorted(predicates, key=lambda item: (item.line_no is None, item.line_no or 0, item.id))
    seen: set[str] = set()
    output = []
    for predicate in ordered:
        if predicate.id in seen:
            continue
        seen.add(predicate.id)
        output.append(predicate)
    return output

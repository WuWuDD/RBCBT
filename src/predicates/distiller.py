import json
from dataclasses import replace
from typing import Any

from src.codegen.executor import ExecutionResult
from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary

from .predicate import Predicate
from .trace_extractor import TraceExtractor


def distill_predicates(
    raw_predicates: list[Predicate],
    execution_result: ExecutionResult,
    code: str = "",
    question: str = "",
    llm: LLMClient | None = None,
    prompts: PromptLibrary | None = None,
) -> list[Predicate]:
    if not raw_predicates:
        return []
    if llm and prompts:
        distilled = _llm_distill_predicates(raw_predicates, question, llm, prompts)
        if distilled:
            return _merge_runtime_evidence(distilled, raw_predicates)
    distilled = _rule_distill_predicates(raw_predicates, execution_result, code=code)
    return _merge_runtime_evidence(distilled, raw_predicates)


def _llm_distill_predicates(
    raw_predicates: list[Predicate],
    question: str,
    llm: LLMClient,
    prompts: PromptLibrary,
) -> list[Predicate]:
    prompt = prompts.format(
        "predicate_distillation",
        question=question,
        predicates=_format_predicates(raw_predicates),
    )
    try:
        parsed = json.loads(llm.generate(prompt))
    except Exception:
        return []

    selected_ids = parsed.get("selected_predicate_ids") if isinstance(parsed, dict) else None
    if not isinstance(selected_ids, list):
        return []

    selected: set[str] = set()
    for item in selected_ids:
        value = str(item).strip()
        if value:
            selected.add(value)
    if not selected:
        return []

    by_id = {predicate.id: predicate for predicate in raw_predicates}
    distilled: list[Predicate] = []
    seen_content: set[str] = set()
    for predicate in sorted(raw_predicates, key=lambda p: (p.line_no is None, p.line_no or 0, p.id)):
        if predicate.id not in selected or predicate.id not in by_id:
            continue
        if predicate.content in seen_content:
            continue
        seen_content.add(predicate.content)
        distilled.append(predicate)
    return distilled


def _rule_distill_predicates(raw_predicates: list[Predicate], execution_result: ExecutionResult, code: str = "") -> list[Predicate]:
    relevant_ids = {p.id for p in raw_predicates if p.type == "answer"}
    relevant_vars = {"answer"}
    if code:
        trace = TraceExtractor().extract(code, raw_predicates)
        relevant_ids.update(trace.relevant_predicate_ids)
        relevant_vars.update(trace.relevant_variables)

    distilled: list[Predicate] = []
    seen_content: set[str] = set()
    preferred = {"answer", "operation", "comparison", "condition", "loop", "function_call", "dependency"}
    for pred in sorted(raw_predicates, key=lambda p: (p.line_no is None, p.line_no or 0, p.id)):
        target = (pred.metadata or {}).get("target")
        variables = set(pred.variables or [])
        keep = pred.id in relevant_ids or pred.type in preferred and (target in relevant_vars or variables.intersection(relevant_vars))
        if pred.type == "answer":
            keep = True
        if not keep or pred.content in seen_content:
            continue
        if pred.type == "assign":
            continue
        if pred.type == "dependency":
            continue
        if pred.type == "constant" and target not in relevant_vars:
            continue
        seen_content.add(pred.content)
        distilled.append(pred)
    return distilled


def _format_predicates(predicates: list[Predicate]) -> str:
    lines = []
    for pred in sorted(predicates, key=lambda p: (p.line_no is None, p.line_no or 0, p.id)):
        variables = ",".join(pred.variables or [])
        target = (pred.metadata or {}).get("target", "")
        lines.append(
            f"- id={pred.id}; type={pred.type}; source={pred.source}; line={pred.line_no}; "
            f"target={target}; variables=[{variables}]; content={pred.content}"
        )
    return "\n".join(lines)

def _merge_runtime_evidence(
    distilled_predicates: list[Predicate],
    raw_predicates: list[Predicate],
) -> list[Predicate]:
    """Attach executed values to selected AST steps and remove paired runtime rows."""
    ast_by_step: dict[tuple[str, int | None], list[Predicate]] = {}
    for predicate in distilled_predicates:
        key = _predicate_step_key(predicate)
        if key is not None and predicate.source == "ast":
            ast_by_step.setdefault(key, []).append(predicate)

    hosts = {
        key: max(candidates, key=_runtime_merge_host_rank)
        for key, candidates in ast_by_step.items()
    }
    runtime_by_step: dict[tuple[str, int | None], list[Predicate]] = {}
    for predicate in raw_predicates:
        key = _predicate_step_key(predicate)
        if key is not None and predicate.source == "execution":
            runtime_by_step.setdefault(key, []).append(predicate)

    merged: list[Predicate] = []
    for predicate in distilled_predicates:
        key = _predicate_step_key(predicate)
        host = hosts.get(key) if key is not None else None
        observations = runtime_by_step.get(key, []) if key is not None else []

        if predicate.source == "execution" and host is not None:
            continue
        if host is not None and predicate.id == host.id and observations:
            merged.append(_with_runtime_metadata(predicate, observations))
        else:
            merged.append(predicate)
    return merged


def _predicate_step_key(predicate: Predicate) -> tuple[str, int] | None:
    target = str((predicate.metadata or {}).get("target") or "").strip()
    if not target or predicate.line_no is None:
        return None
    return target, predicate.line_no


def _runtime_merge_host_rank(predicate: Predicate) -> tuple[int, int, int]:
    type_priority = {
        "answer": 7,
        "function_call": 6,
        "operation": 6,
        "comparison": 5,
        "condition": 5,
        "loop": 4,
        "assign": 3,
        "constant": 2,
        "dependency": 1,
    }
    numeric_id = int(predicate.id[1:]) if predicate.id.startswith("p") and predicate.id[1:].isdigit() else 0
    return (
        int(bool(predicate.depends_on)),
        type_priority.get(predicate.type, 0),
        -numeric_id,
    )


def _with_runtime_metadata(predicate: Predicate, observations: list[Predicate]) -> Predicate:
    ordered = sorted(
        observations,
        key=lambda item: int((item.metadata or {}).get("event_index", -1)),
    )
    latest = ordered[-1]
    latest_metadata = latest.metadata or {}
    metadata: dict[str, Any] = dict(predicate.metadata or {})
    metadata.update(
        {
            "execution_value": latest_metadata.get("value"),
            "execution_event": latest_metadata.get("event"),
            "execution_event_index": latest_metadata.get("event_index"),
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


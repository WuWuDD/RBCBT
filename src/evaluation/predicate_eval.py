import json
from typing import Any

from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.predicates.matcher import exact_predicate_match
from src.predicates.predicate import Predicate


def evaluate_predicates(
    extracted: list[Predicate],
    gold_predicates: list[dict[str, Any]],
    llm: LLMClient | None = None,
    prompts: PromptLibrary | None = None,
) -> dict[str, Any]:
    if not gold_predicates:
        return {"precision": None, "recall": None, "f1": None, "matches": [], "match_mode": "none"}

    matches = _exact_matches(extracted, gold_predicates)
    match_mode = "exact"

    matched_extracted = {match["extracted_id"] for match in matches}
    matched_gold = {int(match["gold_index"]) for match in matches}
    precision = len(matched_extracted) / len(extracted) if extracted else 0.0
    recall = len(matched_gold) / len(gold_predicates) if gold_predicates else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "matches": matches, "match_mode": match_mode}


def evaluate_predicate_sets(
    raw_predicates: list[Predicate],
    essential_predicates: list[Predicate],
    gold_predicates: list[dict[str, Any]],
    llm: LLMClient | None = None,
    prompts: PromptLibrary | None = None,
) -> dict[str, Any]:
    exact = {
        "P_raw": _exact_matches(raw_predicates, gold_predicates),
        "P_ess": _exact_matches(essential_predicates, gold_predicates),
    }
    predicate_sets = {"P_raw": raw_predicates, "P_ess": essential_predicates}
    if gold_predicates and llm and prompts and not llm.mock:
        llm_matches = _batch_llm_matches_for_sets(predicate_sets, gold_predicates, llm, prompts)
        mode = "exact+batch_llm"
    else:
        llm_matches = {"P_raw": [], "P_ess": []}
        mode = "exact"
    return {
        name: _score_matches(
            predicates,
            gold_predicates,
            _merge_unique_matches(exact.get(name, []) + llm_matches.get(name, [])),
            mode if gold_predicates else "none",
        )
        for name, predicates in predicate_sets.items()
    }


def _batch_llm_matches_for_sets(
    predicate_sets: dict[str, list[Predicate]],
    gold_predicates: list[dict[str, Any]],
    llm: LLMClient,
    prompts: PromptLibrary,
) -> dict[str, list[dict[str, Any]]]:
    prompt = prompts.format(
        "predicate_match_sets_batch",
        raw_predicates=_format_extracted(predicate_sets.get("P_raw", [])),
        essential_predicates=_format_extracted(predicate_sets.get("P_ess", [])),
        gold_predicates=_format_gold(gold_predicates),
    )
    try:
        parsed = json.loads(llm.generate(prompt))
    except Exception:
        return {"P_raw": [], "P_ess": []}
    if not isinstance(parsed, dict):
        return {"P_raw": [], "P_ess": []}
    output: dict[str, list[dict[str, Any]]] = {"P_raw": [], "P_ess": []}
    for name in output:
        raw_matches = parsed.get(name, [])
        if not isinstance(raw_matches, list):
            continue
        by_id = {predicate.id: predicate for predicate in predicate_sets.get(name, [])}
        for item in raw_matches:
            if not isinstance(item, dict):
                continue
            extracted_id = str(item.get("extracted_id", "")).strip()
            try:
                gold_index = int(item.get("gold_index"))
            except (TypeError, ValueError):
                continue
            if extracted_id not in by_id or gold_index < 0 or gold_index >= len(gold_predicates):
                continue
            output[name].append(_match_record(by_id[extracted_id], gold_index, gold_predicates[gold_index], "batch_llm"))
    return output


def _score_matches(
    extracted: list[Predicate],
    gold_predicates: list[dict[str, Any]],
    matches: list[dict[str, Any]],
    match_mode: str,
) -> dict[str, Any]:
    if not gold_predicates:
        return {"precision": None, "recall": None, "f1": None, "matches": [], "match_mode": "none"}
    matched_extracted = {match["extracted_id"] for match in matches}
    matched_gold = {int(match["gold_index"]) for match in matches}
    precision = len(matched_extracted) / len(extracted) if extracted else 0.0
    recall = len(matched_gold) / len(gold_predicates) if gold_predicates else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "matches": matches, "match_mode": match_mode}


def _exact_matches(extracted: list[Predicate], gold_predicates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    used_extracted: set[str] = set()
    used_gold: set[int] = set()
    for gold_index, gold in enumerate(gold_predicates):
        if gold_index in used_gold:
            continue
        for pred in extracted:
            if pred.id in used_extracted:
                continue
            if exact_predicate_match(pred, gold):
                used_extracted.add(pred.id)
                used_gold.add(gold_index)
                matches.append(_match_record(pred, gold_index, gold, "exact"))
                break
    return matches


def _merge_unique_matches(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    used_extracted: set[str] = set()
    used_gold: set[int] = set()
    for match in matches:
        extracted_id = str(match.get("extracted_id", ""))
        gold_index = int(match.get("gold_index", -1))
        if extracted_id in used_extracted or gold_index in used_gold:
            continue
        used_extracted.add(extracted_id)
        used_gold.add(gold_index)
        merged.append(match)
    return merged


def _match_record(pred: Predicate, gold_index: int, gold: dict[str, Any], mode: str) -> dict[str, Any]:
    return {
        "extracted_id": pred.id,
        "extracted": pred.content,
        "gold_index": gold_index,
        "gold": gold,
        "match_mode": mode,
    }


def _format_extracted(predicates: list[Predicate]) -> str:
    return "\n".join(f"{predicate.id}: {predicate.content}" for predicate in predicates)


def _format_gold(gold_predicates: list[dict[str, Any]]) -> str:
    return "\n".join(f"{index}: {predicate.get('content', '')}" for index, predicate in enumerate(gold_predicates))

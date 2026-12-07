import json
import random
from dataclasses import dataclass
from statistics import fmean
from typing import Any

from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary

from .predicate import Predicate


DIMENSIONS = ("importance", "sufficiency", "connectivity", "non_redundancy", "conciseness")
DEFAULT_WEIGHTS = {
    "importance": 0.20,
    "sufficiency": 0.25,
    "connectivity": 0.25,
    "non_redundancy": 0.15,
    "conciseness": 0.15,
}
DEFAULT_PERSPECTIVE_PROMPTS = (
    "predicate_set_candidate_reasoning_coverage_first",
    "predicate_set_candidate_bridge_preserving",
    "predicate_set_candidate_minimality_first",
)


@dataclass
class CandidateSet:
    candidate_id: str
    perspective: str
    predicates: list[Predicate]


def optimize_predicate_sets(
    source_predicates: list[Predicate],
    question: str,
    llm: LLMClient,
    prompts: PromptLibrary,
    config: dict[str, Any] | None = None,
    max_retries: int = 0,
    artifacts: dict[str, Any] | None = None,
) -> list[Predicate]:
    """Optimize P_ess over complete, provenance-constrained predicate sets."""
    from .distiller import _format_predicates, _llm_semantic_distill

    cfg = dict(config or {})
    output = artifacts if artifacts is not None else {}
    perspective_prompts = tuple(cfg.get("perspective_prompts") or DEFAULT_PERSPECTIVE_PROMPTS)
    evaluator_repeats = max(1, int(cfg.get("evaluator_repeats", 3)))
    evaluator_seed = int(cfg.get("evaluator_seed", 2026))
    weights = _normalized_weights(cfg.get("weights"))
    source_ids = {predicate.id for predicate in source_predicates}
    formatted_sources = _format_predicates(source_predicates)
    serialized_source_ids = json.dumps(sorted(source_ids), ensure_ascii=False)

    output.clear()
    output.update(
        {
            "strategy": "set_level_best_of_k",
            "selection_gate_protocol": "required_diagnostics_v1",
            "status": "running",
            "source_predicate_count": len(source_predicates),
            "hard_constraint": "Every selected semantic predicate is provenance-grounded in P_raw source ids.",
            "perspective_prompts": ["predicate_distillation", *perspective_prompts],
            "evaluator_repeats": evaluator_repeats,
            "evaluator_seed": evaluator_seed,
            "weights": weights,
            "candidates": [],
            "screening_evaluations": [],
        }
    )

    try:
        original = _llm_semantic_distill(
            source_predicates,
            question,
            llm,
            prompts,
            max_retries=max_retries,
            strict_source_ids=True,
        )
        candidates = [CandidateSet("c0", "balanced_one_shot", original)]
        _validate_provenance_subset(original, source_ids)
        output["candidates"].append(_candidate_artifact(candidates[0], source_ids))

        for index, prompt_name in enumerate(perspective_prompts, start=1):
            request = prompts.format(
                prompt_name,
                question=question,
                predicates=formatted_sources,
                predicate_ids=serialized_source_ids,
            )
            predicates = _semantic_candidate_with_retries(
                source_predicates,
                question,
                llm,
                prompts,
                request,
                max_retries=max_retries,
            )
            _validate_provenance_subset(predicates, source_ids)
            candidate = CandidateSet(f"c{index}", prompt_name, predicates)
            candidates.append(candidate)
            output["candidates"].append(_candidate_artifact(candidate, source_ids))

        screening_passes = []
        for repeat in range(evaluator_repeats):
            ordered = list(candidates)
            random.Random(evaluator_seed + repeat).shuffle(ordered)
            evaluation = _evaluate_sets_with_retries(
                question,
                formatted_sources,
                serialized_source_ids,
                source_ids,
                ordered,
                llm,
                prompts,
                weights,
                evaluation_pass=f"screening_{repeat + 1}",
                max_retries=max_retries,
            )
            screening_passes.append(evaluation)
            output["screening_evaluations"].append(
                {"pass": repeat + 1, "candidate_order": [item.candidate_id for item in ordered], "scores": evaluation}
            )

        screening_summary = _aggregate_evaluations(candidates, screening_passes, weights)
        output["screening_summary"] = screening_summary
        top_two = _top_distinct_candidates(candidates, screening_summary, source_ids, count=2)
        output["refinement_input_candidate_ids"] = [candidate.candidate_id for candidate in top_two]

        critiques = {
            candidate.candidate_id: {
                "critiques": screening_summary[candidate.candidate_id]["critiques"],
                "missing_bridge_source_ids": screening_summary[candidate.candidate_id][
                    "missing_bridge_source_ids"
                ],
                "unsupported_claims": screening_summary[candidate.candidate_id]["unsupported_claims"],
                "redundant_groups": screening_summary[candidate.candidate_id]["redundant_groups"],
                "task_conflict": screening_summary[candidate.candidate_id]["task_conflict"],
            }
            for candidate in top_two
        }
        refinement_request = prompts.format(
            "predicate_set_refinement",
            question=question,
            predicates=formatted_sources,
            predicate_ids=serialized_source_ids,
            top_candidates=_format_candidate_sets(top_two),
            evaluator_critiques=json.dumps(critiques, ensure_ascii=False, indent=2),
        )
        refined_predicates = _semantic_candidate_with_retries(
            source_predicates,
            question,
            llm,
            prompts,
            refinement_request,
            max_retries=max_retries,
        )
        _validate_provenance_subset(refined_predicates, source_ids)
        refined = CandidateSet(f"c{len(candidates)}", "set_level_refinement", refined_predicates)
        candidates.append(refined)
        output["candidates"].append(_candidate_artifact(refined, source_ids))

        final_order = list(candidates)
        random.Random(evaluator_seed + evaluator_repeats).shuffle(final_order)
        final_evaluation = _evaluate_sets_with_retries(
            question,
            formatted_sources,
            serialized_source_ids,
            source_ids,
            final_order,
            llm,
            prompts,
            weights,
            evaluation_pass="final_selection",
            max_retries=max_retries,
        )
        output["final_evaluation"] = {
            "candidate_order": [item.candidate_id for item in final_order],
            "scores": final_evaluation,
        }

        (
            selection_pool,
            selected_gate_tier,
            grounded_candidates,
            conflict_free_candidates,
        ) = _selection_gate(final_order, final_evaluation)
        winner = max(
            selection_pool,
            key=lambda item: _candidate_rank(item, final_evaluation[item.candidate_id]),
        )
        output["final_selection_gate"] = {
            "grounded_candidate_ids": [candidate.candidate_id for candidate in grounded_candidates],
            "conflict_free_candidate_ids": [candidate.candidate_id for candidate in conflict_free_candidates],
            "selection_pool_candidate_ids": [candidate.candidate_id for candidate in selection_pool],
            "selected_tier": selected_gate_tier,
        }
        output["selected_candidate_id"] = winner.candidate_id
        output["selected_perspective"] = winner.perspective
        output["selected_utility"] = final_evaluation[winner.candidate_id]["utility"]
        output["status"] = "complete"
        return winner.predicates
    except Exception as exc:
        output["status"] = "failed"
        output["error"] = str(exc)
        raise


def _semantic_candidate_with_retries(
    source_predicates: list[Predicate],
    question: str,
    llm: LLMClient,
    prompts: PromptLibrary,
    original_prompt: str,
    max_retries: int,
) -> list[Predicate]:
    from .distiller import PredicateDistillationError, _llm_semantic_distill_once, _validate_semantic_graph

    prompt = original_prompt
    for attempt in range(max(0, int(max_retries)) + 1):
        try:
            predicates = _llm_semantic_distill_once(
                source_predicates,
                question,
                llm,
                prompts,
                request_prompt=prompt,
                strict_source_ids=True,
            )
            _validate_semantic_graph(predicates)
            return predicates
        except PredicateDistillationError as exc:
            if hasattr(llm, "invalidate_cache"):
                llm.invalidate_cache(prompt)
            if attempt >= max_retries:
                raise
            prompt = prompts.format(
                "predicate_set_response_repair",
                original_prompt=original_prompt,
                validation_error=str(exc),
            )
    raise PredicateDistillationError("Set-level predicate generation exhausted all retries.")


def _evaluate_sets_with_retries(
    question: str,
    formatted_sources: str,
    serialized_source_ids: str,
    source_ids: set[str],
    candidates: list[CandidateSet],
    llm: LLMClient,
    prompts: PromptLibrary,
    weights: dict[str, float],
    evaluation_pass: str,
    max_retries: int,
) -> dict[str, dict[str, Any]]:
    from .distiller import PredicateDistillationError, _parse_json_object

    alias_to_candidate_id = {
        f"Candidate {index}": candidate.candidate_id
        for index, candidate in enumerate(candidates, start=1)
    }
    candidate_id_to_alias = {candidate_id: alias for alias, candidate_id in alias_to_candidate_id.items()}
    candidate_predicate_ids = {
        candidate_id_to_alias[candidate.candidate_id]: {predicate.id for predicate in candidate.predicates}
        for candidate in candidates
    }
    expected_ids = set(alias_to_candidate_id)
    original_prompt = prompts.format(
        "predicate_set_evaluator",
        question=question,
        predicates=formatted_sources,
        predicate_ids=serialized_source_ids,
        candidate_sets=_format_candidate_sets(candidates, candidate_id_to_alias),
        evaluation_pass=evaluation_pass,
    )
    prompt = original_prompt
    for attempt in range(max(0, int(max_retries)) + 1):
        try:
            response = llm.generate(prompt)
        except Exception as exc:
            error = PredicateDistillationError(f"Set-level evaluator request failed: {exc}")
        else:
            parsed = _parse_json_object(response)
            try:
                anonymous_scores = _parse_evaluations(
                    parsed,
                    expected_ids,
                    weights,
                    source_ids=source_ids,
                    candidate_predicate_ids=candidate_predicate_ids,
                )
                return {
                    alias_to_candidate_id[alias]: scores
                    for alias, scores in anonymous_scores.items()
                }
            except PredicateDistillationError as exc:
                error = exc
        if hasattr(llm, "invalidate_cache"):
            llm.invalidate_cache(prompt)
        if attempt >= max_retries:
            raise error
        prompt = prompts.format(
            "predicate_set_response_repair",
            original_prompt=original_prompt,
            validation_error=str(error),
        )
    raise PredicateDistillationError("Set-level evaluator exhausted all retries.")


def _parse_evaluations(
    parsed: dict[str, Any] | None,
    expected_ids: set[str],
    weights: dict[str, float],
    source_ids: set[str] | None = None,
    candidate_predicate_ids: dict[str, set[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    from .distiller import PredicateDistillationError

    if not isinstance(parsed, dict) or not isinstance(parsed.get("evaluations"), list):
        raise PredicateDistillationError("Set evaluator must return an evaluations list.")
    result: dict[str, dict[str, Any]] = {}
    for item in parsed["evaluations"]:
        if not isinstance(item, dict):
            raise PredicateDistillationError("Every set evaluation must be an object.")
        candidate_id = str(item.get("candidate_id") or "")
        if candidate_id not in expected_ids or candidate_id in result:
            raise PredicateDistillationError(f"Unexpected or duplicate evaluated candidate id: {candidate_id!r}.")
        scores: dict[str, Any] = {}
        for dimension in DIMENSIONS:
            value = item.get(dimension)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= float(value) <= 100:
                raise PredicateDistillationError(
                    f"Candidate {candidate_id} has invalid {dimension} score: {value!r}."
                )
            scores[dimension] = float(value)
        scores["critique"] = str(item.get("critique") or "").strip()
        missing_bridge_source_ids = _required_string_list(item, "missing_bridge_source_ids")
        if source_ids is not None:
            unknown_sources = sorted(set(missing_bridge_source_ids).difference(source_ids))
            if unknown_sources:
                raise PredicateDistillationError(
                    f"Candidate {candidate_id} reports unknown missing bridge source ids: {unknown_sources}."
                )
        allowed_predicate_ids = (
            candidate_predicate_ids.get(candidate_id)
            if candidate_predicate_ids is not None
            else None
        )
        unsupported_claims = _required_string_list(item, "unsupported_claims")
        if allowed_predicate_ids is not None:
            unknown_claims = sorted(set(unsupported_claims).difference(allowed_predicate_ids))
            if unknown_claims:
                raise PredicateDistillationError(
                    f"Candidate {candidate_id} reports unknown unsupported predicate ids: {unknown_claims}."
                )
        redundant_groups = _required_redundant_groups(
            item,
            allowed_predicate_ids,
            candidate_id,
        )
        task_conflict = item.get("task_conflict")
        if not isinstance(task_conflict, bool):
            raise PredicateDistillationError(
                f"Candidate {candidate_id} must return a boolean task_conflict field."
            )
        scores["missing_bridge_source_ids"] = missing_bridge_source_ids
        scores["unsupported_claims"] = unsupported_claims
        scores["redundant_groups"] = redundant_groups
        scores["task_conflict"] = task_conflict
        scores["utility"] = _utility(scores, weights)
        result[candidate_id] = scores
    missing = expected_ids.difference(result)
    if missing:
        raise PredicateDistillationError(f"Set evaluator omitted candidates: {sorted(missing)}.")
    return result


def _aggregate_evaluations(
    candidates: list[CandidateSet],
    passes: list[dict[str, dict[str, Any]]],
    weights: dict[str, float],
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        candidate_id = candidate.candidate_id
        scores = {
            dimension: fmean(evaluation[candidate_id][dimension] for evaluation in passes)
            for dimension in DIMENSIONS
        }
        scores["utility"] = _utility(scores, weights)
        scores["critiques"] = [evaluation[candidate_id]["critique"] for evaluation in passes]
        scores["missing_bridge_source_ids"] = _unique_strings(
            source_id
            for evaluation in passes
            for source_id in evaluation[candidate_id]["missing_bridge_source_ids"]
        )
        scores["unsupported_claims"] = _unique_strings(
            claim
            for evaluation in passes
            for claim in evaluation[candidate_id]["unsupported_claims"]
        )
        scores["redundant_groups"] = _unique_groups(
            group
            for evaluation in passes
            for group in evaluation[candidate_id]["redundant_groups"]
        )
        conflict_votes = sum(bool(evaluation[candidate_id]["task_conflict"]) for evaluation in passes)
        scores["task_conflict_votes"] = conflict_votes
        scores["task_conflict"] = conflict_votes > len(passes) / 2
        summary[candidate_id] = scores
    return summary


def _top_distinct_candidates(
    candidates: list[CandidateSet],
    summary: dict[str, dict[str, Any]],
    source_ids: set[str],
    count: int,
) -> list[CandidateSet]:
    ranked = sorted(
        candidates,
        key=lambda item: _candidate_rank(item, summary[item.candidate_id]),
        reverse=True,
    )
    selected = []
    signatures = set()
    for candidate in ranked:
        signature = _selection_signature(candidate.predicates, source_ids)
        if signature in signatures:
            continue
        signatures.add(signature)
        selected.append(candidate)
        if len(selected) == count:
            return selected
    for candidate in ranked:
        if candidate not in selected:
            selected.append(candidate)
        if len(selected) == count:
            return selected
    return selected


def _selection_signature(predicates: list[Predicate], source_ids: set[str]) -> tuple[str, ...]:
    selected = set()
    for predicate in predicates:
        selected.update(str(value) for value in (predicate.metadata or {}).get("provenance_ids", []))
    return tuple(sorted(selected.intersection(source_ids)))


def _validate_provenance_subset(predicates: list[Predicate], source_ids: set[str]) -> None:
    from .distiller import PredicateDistillationError

    used = []
    for predicate in predicates:
        provenance = [str(value) for value in (predicate.metadata or {}).get("provenance_ids", [])]
        if not provenance:
            raise PredicateDistillationError(f"Predicate {predicate.id} has no P_raw provenance.")
        unknown = set(provenance).difference(source_ids)
        if unknown:
            raise PredicateDistillationError(
                f"Predicate {predicate.id} uses source ids outside P_raw: {sorted(unknown)}."
            )
        used.extend(provenance)
    duplicates = sorted({source_id for source_id in used if used.count(source_id) > 1})
    if duplicates:
        raise PredicateDistillationError(f"Source ids occur in multiple selected predicates: {duplicates}.")


def _candidate_artifact(candidate: CandidateSet, source_ids: set[str]) -> dict[str, Any]:
    selected_ids = list(_selection_signature(candidate.predicates, source_ids))
    return {
        "candidate_id": candidate.candidate_id,
        "perspective": candidate.perspective,
        "predicate_count": len(candidate.predicates),
        "selected_source_ids": selected_ids,
        "omitted_source_ids": sorted(source_ids.difference(selected_ids)),
        "semantic_predicates": [predicate.to_dict() for predicate in candidate.predicates],
    }


def _format_candidate_sets(
    candidates: list[CandidateSet],
    aliases: dict[str, str] | None = None,
) -> str:
    payload = []
    for candidate in candidates:
        payload.append(
            {
                "candidate_id": (aliases or {}).get(candidate.candidate_id, candidate.candidate_id),
                "semantic_predicates": [predicate.to_dict() for predicate in candidate.predicates],
            }
        )
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


def _normalized_weights(values: Any) -> dict[str, float]:
    from .distiller import PredicateDistillationError

    supplied = values if isinstance(values, dict) else {}
    weights = {dimension: float(supplied.get(dimension, DEFAULT_WEIGHTS[dimension])) for dimension in DIMENSIONS}
    if any(value < 0 for value in weights.values()) or sum(weights.values()) <= 0:
        raise PredicateDistillationError("Set-level evaluator weights must be non-negative with a positive sum.")
    total = sum(weights.values())
    return {dimension: value / total for dimension, value in weights.items()}


def _utility(scores: dict[str, Any], weights: dict[str, float]) -> float:
    return round(sum(weights[dimension] * float(scores[dimension]) for dimension in DIMENSIONS), 6)


def _passes_substantive_grounding_gate(scores: dict[str, Any]) -> bool:
    return (
        not bool(scores.get("task_conflict"))
        and not scores.get("missing_bridge_source_ids")
        and not scores.get("unsupported_claims")
    )


def _selection_gate(
    candidates: list[CandidateSet],
    evaluations: dict[str, dict[str, Any]],
) -> tuple[list[CandidateSet], str, list[CandidateSet], list[CandidateSet]]:
    grounded = [
        candidate
        for candidate in candidates
        if _passes_substantive_grounding_gate(evaluations[candidate.candidate_id])
    ]
    conflict_free = [
        candidate
        for candidate in candidates
        if not evaluations[candidate.candidate_id]["task_conflict"]
    ]
    if grounded:
        return grounded, "fully_grounded", grounded, conflict_free
    if conflict_free:
        return conflict_free, "conflict_free", grounded, conflict_free
    return candidates, "all_structurally_valid", grounded, conflict_free


def _candidate_rank(candidate: CandidateSet, scores: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(scores["utility"]),
        float(scores["sufficiency"]),
        float(scores["connectivity"]),
        float(scores["importance"]),
        float(scores["non_redundancy"]),
        float(scores["conciseness"]),
        -float(len(candidate.predicates)),
    )



def _required_string_list(item: dict[str, Any], field: str) -> list[str]:
    from .distiller import PredicateDistillationError

    if field not in item or not isinstance(item[field], list):
        raise PredicateDistillationError(f"Set evaluator field {field} must be a list.")
    if any(not isinstance(value, str) or not value.strip() for value in item[field]):
        raise PredicateDistillationError(f"Set evaluator field {field} must contain non-empty strings.")
    return _unique_strings(value.strip() for value in item[field])


def _required_redundant_groups(
    item: dict[str, Any],
    allowed_predicate_ids: set[str] | None,
    candidate_id: str,
) -> list[list[str]]:
    from .distiller import PredicateDistillationError

    values = item.get("redundant_groups")
    if not isinstance(values, list):
        raise PredicateDistillationError("Set evaluator field redundant_groups must be a list.")
    groups: list[list[str]] = []
    for group in values:
        if not isinstance(group, list) or len(group) < 2:
            raise PredicateDistillationError(
                f"Candidate {candidate_id} redundant groups must each contain at least two predicate ids."
            )
        if any(not isinstance(value, str) or not value.strip() for value in group):
            raise PredicateDistillationError(
                f"Candidate {candidate_id} redundant groups must contain non-empty predicate ids."
            )
        normalized = list(dict.fromkeys(value.strip() for value in group))
        if len(normalized) < 2:
            raise PredicateDistillationError(
                f"Candidate {candidate_id} redundant groups must contain distinct predicate ids."
            )
        if allowed_predicate_ids is not None:
            unknown = sorted(set(normalized).difference(allowed_predicate_ids))
            if unknown:
                raise PredicateDistillationError(
                    f"Candidate {candidate_id} reports unknown redundant predicate ids: {unknown}."
                )
        groups.append(normalized)
    return _unique_groups(groups)


def _unique_groups(values: Any) -> list[list[str]]:
    result: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for value in values:
        normalized = tuple(str(item) for item in value)
        if normalized not in seen:
            seen.add(normalized)
            result.append(list(normalized))
    return result


def _unique_strings(values: Any) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values))

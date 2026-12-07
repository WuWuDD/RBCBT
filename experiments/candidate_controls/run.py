"""Task-only Self-Refine controls with shared revisions and two final variants."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
from statistics import mean
from typing import Any

from experiments.candidate_controls.client import CandidateClient
from experiments.candidate_controls.cache_store import merge_run_caches
from experiments.candidate_controls.common import (
    complete_usage, paired_summary, parse_object, persist, project_path, save_jsonl, source_rows,
    stored_rows, strict_paired_judge, validated_call,
)
from experiments.candidate_controls.tables import render_result_table
from src.evaluation.explanation_length import word_count
from src.llm.prompts import PromptLibrary
from src.utils.hashing import stable_hash
from src.utils.io import read_jsonl, read_yaml, write_json


LOGGER = logging.getLogger(__name__)
MATCHED = "Candidate_length_matched"
UNMATCHED = "Candidate_unmatched"
DIRECT = "R_A_length_matched"
METHODS = ("R_star_final", MATCHED, UNMATCHED, DIRECT)
DIMENSIONS = ("clarity", "completeness", "coherence", "faithfulness", "overall")
PRE_SHARED_STORAGE_HASHES = {
    "runner": "f51886c529f48f00e2ec6ad0c889eef3a490fe75b6f6875a8435cbf490027ebb",
    "candidate_client": "4d014e6faf8ae7b8851e2666c4245ad0635a29f338b00250f45371590c5f8207",
    "usage": "d5bdc853d196305d1cb173a6ab8796674d7d7eb68489dd4481a387bcc02d0e89",
    "config": "af6a92f961a34eb6aa85233ff9cfe3bf5ac6b82217d5990477a3a96119e3f4c4",
}


def compatible_storage_migration(current: dict[str, Any], expected: dict[str, Any]) -> bool:
    old_hashes, new_hashes = current.get("input_hashes", {}), expected["input_hashes"]
    if any(old_hashes.get(key) != value for key, value in PRE_SHARED_STORAGE_HASHES.items()):
        return False
    if any(current.get(key) != expected.get(key) for key in
           ("design", "source_ids", "search", "llm", "judge", "length_reference", "budget_reference")):
        return False
    if any(old_hashes.get(key) != value for key, value in new_hashes.items()
           if key not in {*PRE_SHARED_STORAGE_HASHES, "cache_store"}):
        return False
    return expected["statistics"] == {"bootstrap_samples": 2000, "permutation_samples": 5000, "seed": 2026}


def validate_settings(settings: dict[str, Any]) -> None:
    search = settings["search"]
    if search.get("strategy", "self_refine") != "self_refine":
        raise ValueError("Only self_refine is supported; the old candidate-selection mode was removed")
    if any(key in search for key in ("num_candidates", "candidate_temperature", "selector_seed")):
        raise ValueError("Remove obsolete candidate settings; use search.refine_rounds")
    for key, minimum in (("refine_rounds", 0), ("parse_retries", 0)):
        if isinstance(search[key], bool) or not isinstance(search[key], int) or search[key] < minimum:
            raise ValueError(f"search.{key} must be an integer >= {minimum}")
    maximum = search.get("max_feedback_issues")
    if maximum is not None and (isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 0):
        raise ValueError("search.max_feedback_issues must be a nonnegative integer or null")
    if not isinstance(search.get("refinement_label", "Self-Refine"), str) or not search.get("refinement_label", "Self-Refine").strip():
        raise ValueError("search.refinement_label must be nonempty text")
    if not 0 < float(settings["budget"]["relative_tolerance"]) < 1:
        raise ValueError("budget.relative_tolerance must be between 0 and 1")


def budget_reference(settings: dict[str, Any]) -> dict[str, Any]:
    if not settings["budget"].get("reference_file"):
        return {"combined_generation_target_tokens": None,
                "basis": "No measured comparable budget supplied; token usage is reported without a matching claim."}
    path = project_path(settings["budget"]["reference_file"])
    reference = json.loads(path.read_text(encoding="utf-8"))
    target = reference.get("combined_generation_target_tokens")
    if isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(target) or target <= 0:
        raise ValueError("Budget reference needs a positive measured combined_generation_target_tokens")
    return {**reference, "path": str(path), "hash": stable_hash(path.read_text(encoding="utf-8"))}


def preflight_prompts(settings: dict[str, Any]) -> None:
    generation = PromptLibrary(project_path(settings["prompts"]))
    evaluation = PromptLibrary(project_path(settings["evaluation_prompts"]))
    inputs = {"question": "TASK", "current": "{}", "feedback": "{}", "target_words": 100,
              "explanations": "[Explanation 1]\nTEXT"}
    for library, names in ((generation, ("self_refine_initial", "self_refine_feedback", "self_refine_revise",
                                         "final_length_matched", "final_unconstrained", "R_A_length_matched")),
                           (evaluation, ("llm_judge",))):
        for name in names:
            if not isinstance(library.templates.get(name), str) or not library.templates[name].strip():
                raise ValueError(f"Missing or empty prompt template: {name}")
            try:
                library.format(name, **inputs)
            except (KeyError, ValueError, IndexError) as exc:
                raise ValueError(f"Cannot format prompt {name}: {exc}. Check placeholders and escape literal JSON braces as {{{{ / }}}}.") from exc


def prompt_library(settings: dict[str, Any], run_dir: Path, evaluation: bool = False) -> PromptLibrary:
    snapshot = run_dir / ("evaluation_prompts_snapshot.yaml" if evaluation else "prompts_snapshot.yaml")
    return PromptLibrary(snapshot if snapshot.exists() else project_path(
        settings["evaluation_prompts" if evaluation else "prompts"]))


def save_prompt_snapshots(paths: dict[str, Path], run_dir: Path) -> None:
    for source_path, filename in ((paths["prompts"], "prompts_snapshot.yaml"),
                                  (paths["evaluation_prompts"], "evaluation_prompts_snapshot.yaml")):
        snapshot = run_dir / filename
        text = source_path.read_text(encoding="utf-8")
        if snapshot.exists():
            if snapshot.read_text(encoding="utf-8") != text:
                raise ValueError(f"Saved prompt snapshot differs from the run inputs: {snapshot}")
        else:
            snapshot.write_text(text, encoding="utf-8")


def prepare(settings: dict[str, Any], run_dir: Path, source: list[dict[str, Any]]) -> dict[str, Any]:
    preflight_prompts(settings)
    paths = {"config": project_path(settings["config_file"]), "prompts": project_path(settings["prompts"]),
             "evaluation_prompts": project_path(settings["evaluation_prompts"]),
             "source_results": project_path(settings["source_results"]), "runner": Path(__file__),
             "candidate_client": Path(__file__).with_name("client.py"),
             "common": Path(__file__).with_name("common.py"),
             "usage": Path(__file__).with_name("usage.py"),
             "cache_store": Path(__file__).with_name("cache_store.py"),
             "tables": Path(__file__).with_name("tables.py")}
    manifest = {"design": "self_refine_feedback_revision_two_final_variants",
                "source_ids": [str(row["id"]) for row in source],
                "input_hashes": {key: stable_hash(path.read_text(encoding="utf-8")) for key, path in paths.items()},
                "search": settings["search"], "llm": settings["llm"], "judge": settings["judge"],
                "statistics": settings["statistics"],
                "cache": {"schema": 2, "directory": str(project_path(settings.get("cache_dir", "experiments/candidate_controls/cache")))},
                "length_reference": settings["length_reference"], "budget_reference": budget_reference(settings)}
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "manifest.json"
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        comparison = {key: value for key, value in current.items() if key not in ("generation_manifest", "migration")}
        if comparison == manifest:
            save_prompt_snapshots(paths, run_dir)
            return current
        if not compatible_storage_migration(current, manifest):
            raise ValueError("Refinement count, prompts, code, source, or model changed. Use a new --run-name")
        manifest["generation_manifest"] = current.get("generation_manifest", current)
        manifest["migration"] = "Shared-cache storage upgrade only; preserve the original generation fingerprints and saved results."
    write_json(path, manifest)
    save_prompt_snapshots(paths, run_dir)
    return manifest


def make_client(settings: dict[str, Any], run_dir: Path) -> CandidateClient:
    llm = settings["llm"]
    return CandidateClient(model=llm["model"], base_url=llm["base_url"], mock=False,
                           cache_dir=project_path(settings.get("cache_dir", "experiments/candidate_controls/cache")),
                           usage_path=run_dir / "usage_events.jsonl",
                           default_max_tokens=int(llm["max_tokens"]),
                           empty_response_retries=int(llm.get("empty_response_retries", 2)),
                           request_timeout_seconds=float(llm.get("request_timeout_seconds", 180)),
                           transport_retries=int(llm.get("transport_retries", 2)),
                           retry_backoff_seconds=float(llm.get("retry_backoff_seconds", 1)),
                           reasoning_effort=llm.get("reasoning_effort"))


def call(llm: CandidateClient, prompts: PromptLibrary, template: str, fields: tuple[str, ...],
         settings: dict[str, Any], temperature: float | None = None, **inputs: Any) -> dict[str, Any]:
    return validated_call(llm, prompts.format(template, **inputs), fields,
                          float(settings["llm"]["temperature"] if temperature is None else temperature),
                          int(settings["llm"]["max_tokens"]), int(settings["search"]["parse_retries"]),
                          max_feedback_issues=(settings["search"].get("max_feedback_issues")
                                               if template == "self_refine_feedback" else None))


def revision_activity(previous: dict[str, Any], output: dict[str, Any], feedback: dict[str, Any]) -> dict[str, Any]:
    answer_changed = previous["answer"] != output["answer"]
    explanation_changed = previous["explanation"] != output["explanation"]
    return {"issue_count": len(feedback["issues"]), "no_issues": not feedback["issues"],
            "answer_changed": answer_changed, "explanation_changed": explanation_changed,
            "unchanged": not answer_changed and not explanation_changed}


def search_stage(settings: dict[str, Any], run_dir: Path, source: list[dict[str, Any]], limit: int,
                 llm: CandidateClient, manifest: dict[str, Any]) -> None:
    self_refine_stage(settings, run_dir, source, limit, llm, manifest)


def self_refine_stage(settings: dict[str, Any], run_dir: Path, source: list[dict[str, Any]], limit: int,
                      llm: CandidateClient, manifest: dict[str, Any]) -> None:
    path = run_dir / "search_results.jsonl"
    saved = stored_rows(path)
    ids = [str(row["id"]) for row in source]
    prompts = prompt_library(settings, run_dir)
    for index, row in enumerate(source[:limit], 1):
        row_id = str(row["id"])
        signature = stable_hash({"manifest": manifest.get("generation_manifest", manifest),
                                 "id": row_id, "question": row["question"]})
        state = saved.get(row_id) or {"id": row_id, "fingerprint": signature,
                                     "strategy": "self_refine", "checkpoints": []}
        if state["fingerprint"] != signature:
            raise ValueError(f"Self-Refine input changed: {row_id}")
        if state.get("status") == "complete":
            LOGGER.info("self_refine %d/%d cached row %s", index, limit, row_id)
            continue
        try:
            if not state["checkpoints"]:
                llm.set_request_context(instance_id=row_id, pipeline_stage="self_refine_initial")
                initial = call(llm, prompts, "self_refine_initial", ("answer", "explanation"), settings,
                               question=row["question"])
                state["checkpoints"].append({"round": 0, "output": initial})
                state["status"] = "in_progress"
                saved[row_id] = state
                persist(path, ids, saved)
            current = state["checkpoints"][-1]["output"]
            for round_index in range(len(state["checkpoints"]), settings["search"]["refine_rounds"] + 1):
                if not state.get("pending_feedback"):
                    llm.set_request_context(instance_id=row_id, pipeline_stage=f"self_refine_feedback_{round_index}")
                    feedback = call(llm, prompts, "self_refine_feedback", ("issues", "feedback"), settings,
                                    question=row["question"], current=json.dumps(current, ensure_ascii=False))
                    state["pending_feedback"] = {"round": round_index, "output": feedback}
                    saved[row_id] = state
                    persist(path, ids, saved)
                pending = state["pending_feedback"]
                if pending["round"] != round_index:
                    raise ValueError("Saved feedback round differs from the next revision")
                feedback = pending["output"]
                parse_object(json.dumps(feedback, ensure_ascii=False), ("issues", "feedback"),
                             max_feedback_issues=settings["search"].get("max_feedback_issues"))
                previous = current
                event_start = len(getattr(llm, "events", []))
                llm.set_request_context(instance_id=row_id, pipeline_stage=f"self_refine_revise_{round_index}")
                current = call(llm, prompts, "self_refine_revise", ("answer", "explanation"), settings,
                               question=row["question"], current=json.dumps(current, ensure_ascii=False),
                               feedback=json.dumps(feedback, ensure_ascii=False))
                activity = revision_activity(previous, current, feedback)
                state["checkpoints"].append({"round": round_index, "feedback": feedback, "output": current,
                                             "activity": activity})
                state.pop("pending_feedback")
                saved[row_id] = state
                persist(path, ids, saved)
                revision_usage = complete_usage(getattr(llm, "events", [])[event_start:])
                LOGGER.info("self_refine %d/%d %s round %d/%d issues=%d unchanged=%s revision_api=%d revision_cache=%d",
                            index, limit, row_id, round_index, settings["search"]["refine_rounds"],
                            activity["issue_count"], activity["unchanged"], revision_usage["api_responses"], revision_usage["cache_hits"])
            state.update({"status": "complete", "output": current})
            state.pop("error", None)
        except Exception as exc:
            LOGGER.exception("Self-Refine failed: %s", row_id)
            state.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        saved[row_id] = state
        persist(path, ids, saved)
        LOGGER.info("self_refine %d/%d %s %s", index, limit, row_id, state["status"])


def final_stage(settings: dict[str, Any], run_dir: Path, source: list[dict[str, Any]],
                limit: int, llm: CandidateClient) -> None:
    parents = stored_rows(run_dir / "search_results.jsonl")
    path = run_dir / "final_results.jsonl"
    saved = stored_rows(path)
    ids = [str(row["id"]) for row in source]
    prompts = prompt_library(settings, run_dir)
    for index, row in enumerate(source[:limit], 1):
        row_id = str(row["id"])
        parent = parents.get(row_id) or {}
        if parent.get("status") != "complete":
            saved[row_id] = {"id": row_id, "status": "blocked", "reason": "search incomplete", "variants": {}}
            persist(path, ids, saved)
            continue
        signature = stable_hash({"parent": parent["fingerprint"], "current": parent["output"],
                                 "target_words": word_count(row[settings["length_reference"]])})
        state = saved.get(row_id) or {}
        if state.get("fingerprint") and state["fingerprint"] != signature:
            raise ValueError(f"Final branch input changed: {row_id}")
        variants = state.setdefault("variants", {})
        for method, template, stage in ((MATCHED, "final_length_matched", "candidate_final_matched"),
                                        (UNMATCHED, "final_unconstrained", "candidate_final_unmatched")):
            if variants.get(method, {}).get("status") == "complete":
                continue
            llm.set_request_context(instance_id=row_id, pipeline_stage=stage)
            try:
                inputs = {"question": row["question"], "current": json.dumps(parent["output"], ensure_ascii=False)}
                if method == MATCHED:
                    inputs["target_words"] = word_count(row[settings["length_reference"]])
                output = call(llm, prompts, template, ("answer", "explanation"), settings, **inputs)
                variants[method] = {"status": "complete", **output, "word_count": word_count(output["explanation"])}
            except Exception as exc:
                LOGGER.exception("Final generation failed: %s %s", row_id, method)
                variants[method] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            state.update({"id": row_id, "fingerprint": signature,
                          "shared_search_fingerprint": parent["fingerprint"],
                          "status": "complete" if all(variants.get(m, {}).get("status") == "complete"
                                                       for m in (MATCHED, UNMATCHED)) else "incomplete"})
            saved[row_id] = state
            persist(path, ids, saved)
        LOGGER.info("finals %d/%d %s %s", index, limit, row_id, state["status"])


def direct_stage(settings: dict[str, Any], run_dir: Path, source: list[dict[str, Any]],
                 limit: int, llm: CandidateClient) -> None:
    path = run_dir / "direct_results.jsonl"
    saved = stored_rows(path)
    ids = [str(row["id"]) for row in source]
    prompts = prompt_library(settings, run_dir)
    for index, row in enumerate(source[:limit], 1):
        row_id = str(row["id"])
        if saved.get(row_id, {}).get("status") == "complete":
            continue
        llm.set_request_context(instance_id=row_id, pipeline_stage="R_A_length_matched")
        try:
            text = llm.generate(prompts.format("R_A_length_matched", question=row["question"],
                                               target_words=word_count(row[settings["length_reference"]])),
                                temperature=float(settings["llm"]["temperature"]),
                                max_tokens=int(settings["llm"]["max_tokens"])).strip()
            if not text:
                raise ValueError("Empty direct explanation")
            result = {"id": row_id, "status": "complete", "explanation": text, "word_count": word_count(text)}
        except Exception as exc:
            LOGGER.exception("Direct generation failed: %s", row_id)
            result = {"id": row_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        saved[row_id] = result
        persist(path, ids, saved)
        LOGGER.info("direct %d/%d %s %s", index, limit, row_id, result["status"])


def explanation_set(row: dict[str, Any], finals: dict[str, Any], direct: dict[str, Any]) -> dict[str, str] | None:
    variants = finals.get("variants") or {}
    if (direct.get("status") != "complete" or
            any(variants.get(method, {}).get("status") != "complete" for method in (MATCHED, UNMATCHED))):
        return None
    return {"R_star_final": row["R_star"], MATCHED: variants[MATCHED]["explanation"],
            UNMATCHED: variants[UNMATCHED]["explanation"], DIRECT: direct["explanation"]}


def judge_stage(settings: dict[str, Any], run_dir: Path, source: list[dict[str, Any]],
                limit: int, llm: CandidateClient) -> None:
    finals = stored_rows(run_dir / "final_results.jsonl")
    direct = stored_rows(run_dir / "direct_results.jsonl")
    path = run_dir / "joint_judge.jsonl"
    saved = stored_rows(path)
    ids = [str(row["id"]) for row in source]
    prompts = prompt_library(settings, run_dir, evaluation=True)
    for index, row in enumerate(source[:limit], 1):
        row_id = str(row["id"])
        explanations = explanation_set(row, finals.get(row_id, {}), direct.get(row_id, {}))
        if explanations is None:
            result = {"id": row_id, "status": "unpaired"}
        else:
            signature = stable_hash({"question": row["question"], "explanations": explanations,
                                     "judge": settings["judge"], "rubric": prompts.templates["llm_judge"],
                                     "llm": settings["llm"]})
            prior = saved.get(row_id) or {}
            if prior.get("status") == "complete" and prior.get("fingerprint") == signature:
                continue
            llm.set_request_context(instance_id=row_id, pipeline_stage="candidate_joint_judge")
            try:
                judged = strict_paired_judge(row["question"], explanations, llm, prompts, settings["judge"], row_id)
                result = {"id": row_id, "status": "complete", "fingerprint": signature,
                          "scores": judged["scores"], "judge_passes": judged["passes"],
                          "word_counts": {method: word_count(text) for method, text in explanations.items()}}
            except Exception as exc:
                LOGGER.exception("Joint evaluation failed: %s", row_id)
                result = {"id": row_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        saved[row_id] = result
        persist(path, ids, saved)
        LOGGER.info("judge %d/%d %s %s", index, limit, row_id, result["status"])


def token_report(settings: dict[str, Any], run_dir: Path, rows: list[dict[str, Any]],
                 paired_ids: set[str], manifest: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    finals = stored_rows(run_dir / "final_results.jsonl")
    direct = stored_rows(run_dir / "direct_results.jsonl")
    ids = [str(row["id"]) for row in rows]
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {row_id: {} for row_id in ids}
    events_path = run_dir / "usage_events.jsonl"
    if events_path.exists():
        for event in read_jsonl(events_path):
            row_id = str(event.get("instance_id") or "")
            if row_id in grouped:
                grouped[row_id].setdefault(str(event.get("pipeline_stage") or ""), []).append(event)
    details = []
    prefix_stages = {"self_refine_initial"} | {
        f"self_refine_{stage}_{index}" for stage in ("feedback", "revise")
        for index in range(1, settings["search"]["refine_rounds"] + 1)}
    for row in rows:
        row_id = str(row["id"])
        stages = grouped[row_id]
        prefix = [event for stage, events in stages.items() if stage in prefix_stages for event in events]
        missing_prefix_stages = sorted(prefix_stages - set(stages))
        variable = [event for stage, events in stages.items()
                    if stage.startswith("self_refine_feedback_") or stage.startswith("self_refine_revise_")
                    for event in events]
        matched = stages.get("candidate_final_matched", [])
        unmatched = stages.get("candidate_final_unmatched", [])
        direct_events = stages.get("R_A_length_matched", [])
        variants = finals.get(row_id, {}).get("variants") or {}
        methods = {MATCHED: complete_usage(prefix + matched), UNMATCHED: complete_usage(prefix + unmatched),
                   DIRECT: complete_usage(direct_events)}
        for method, events in ((MATCHED, matched), (UNMATCHED, unmatched)):
            methods[method]["status"] = variants.get(method, {}).get("status", "missing")
            if missing_prefix_stages or not events:
                methods[method]["total_tokens"] = None
        methods[DIRECT]["status"] = direct.get(row_id, {}).get("status", "missing")
        combined = complete_usage(prefix + matched + unmatched + direct_events)
        ready = all(item["status"] == "complete" for item in methods.values())
        if missing_prefix_stages or not all((matched, unmatched, direct_events)):
            combined["total_tokens"] = None
        details.append({"id": row_id, "paired_evaluated": row_id in paired_ids, "methods": methods,
                        "all_generation_complete": ready, "combined_generation": combined,
                        "missing_prefix_usage_stages": missing_prefix_stages,
                        "refinement_usage": complete_usage(variable)})
    report = {}
    for method in (MATCHED, UNMATCHED, DIRECT):
        complete = [item["methods"][method] for item in details if item["methods"][method]["status"] == "complete"]
        paired = [item["methods"][method] for item in details if item["paired_evaluated"]
                  and item["methods"][method]["status"] == "complete"]
        values: dict[str, Any] = {"complete_n": len(complete), "paired_n": len(paired)}
        for suffix, subset in (("complete", complete), ("paired", paired)):
            full = [item["total_tokens"] for item in subset if item["total_tokens"] is not None]
            values[f"full_token_usage_known_n_{suffix}"] = len(full)
            values[f"total_tokens_mean_{suffix}"] = mean(full) if full else None
            values[f"total_tokens_sum_{suffix}"] = sum(full) if full else None
            observed = [item["api_total_tokens"] for item in subset
                        if item["logical_calls"] and item["unknown_api_usage"] == 0]
            values[f"api_token_usage_known_n_{suffix}"] = len(observed)
            values[f"actual_api_tokens_mean_{suffix}"] = mean(observed) if observed else None
        for field in ("cache_equivalent_tokens", "prompt_tokens", "completion_tokens", "reasoning_tokens"):
            known = [item[field] for item in paired if item[field] is not None]
            values[f"{field}_mean_paired"] = mean(known) if known else None
        for field in ("logical_calls", "api_responses", "cache_hits", "unique_request_keys"):
            known = [item[field] for item in paired if item[field] is not None]
            values[f"{field}_mean_paired"] = mean(known) if known else None
        values["unknown_usage_events"] = sum(item["unknown_usage_events"] for item in complete)
        report[method] = values
    known = [item for item in details if item["all_generation_complete"]
             and item["combined_generation"]["total_tokens"] is not None]
    measured = mean(item["combined_generation"]["total_tokens"] for item in known) if known else None
    target = manifest["budget_reference"]["combined_generation_target_tokens"]
    gap = (measured - target) / target if measured is not None and target is not None and target > 0 else None
    variable = [item["refinement_usage"]["total_tokens"] for item in known]
    estimated_rounds = None
    if target is not None and measured is not None and variable and all(value is not None for value in variable) and mean(variable) > 0:
        fixed = measured - mean(variable)
        rounds = settings["search"]["refine_rounds"]
        estimated_rounds = max(0, round((target - fixed) / (mean(variable) / rounds))) if rounds else None
    budget = {"reference": manifest["budget_reference"], "measured_complete_n": len(known),
              "target_combined_tokens": target, "measured_combined_tokens_mean": measured,
              "measured_combined_actual_api_tokens_mean": mean(item["combined_generation"]["api_total_tokens"]
                                                               for item in known) if known else None,
              "relative_gap": gap, "relative_tolerance": settings["budget"]["relative_tolerance"],
              "within_tolerance": abs(gap) <= settings["budget"]["relative_tolerance"] if gap is not None else None,
              "suggested_refine_rounds": estimated_rounds,
              "suggestion_uses_quality_scores": False,
              "note": "Suggestions use observed variable-stage token usage only, not quality scores. No calls are added automatically. A missing target means budget matching is unverified."}
    save_jsonl(run_dir / "token_usage_by_instance.jsonl", details)
    write_json(run_dir / "calibration.json", budget)
    return report, budget


def summarize_activity(rows: list[dict[str, Any]], search: dict[str, Any],
                       paired_ids: set[str], run_dir: Path) -> dict[str, Any]:
    details = []
    for row in rows:
        row_id = str(row["id"])
        state = search.get(row_id, {})
        checkpoints = state.get("checkpoints") or []
        activities = [revision_activity(previous["output"], current["output"], current["feedback"])
                      for previous, current in zip(checkpoints, checkpoints[1:])]
        details.append({"id": row_id, "status": state.get("status", "missing"),
                        "paired_evaluated": row_id in paired_ids, "completed_rounds": len(activities),
                        "no_issue_rounds": sum(item["no_issues"] for item in activities),
                        "unchanged_rounds": sum(item["unchanged"] for item in activities),
                        "answer_change_rounds": sum(item["answer_changed"] for item in activities),
                        "answer_changes_without_issues": sum(item["answer_changed"] and item["no_issues"] for item in activities),
                        "unique_outputs": len({(cp["output"]["answer"], cp["output"]["explanation"])
                                               for cp in checkpoints})})
    save_jsonl(run_dir / "refinement_activity.jsonl", details)
    paired = [item for item in details if item["paired_evaluated"] and item["status"] == "complete"]
    return {"paired_n": len(paired), **{
        f"mean_{field}": mean(item[field] for item in paired) if paired else None
        for field in ("completed_rounds", "no_issue_rounds", "unchanged_rounds", "answer_change_rounds",
                      "answer_changes_without_issues", "unique_outputs")},
        "note": "Changes are exact answer/explanation string changes, not verified improvements. Cache replays are not independent new reasoning."}


def summarize(settings: dict[str, Any], run_dir: Path, source: list[dict[str, Any]],
              limit: int, manifest: dict[str, Any]) -> dict[str, Any]:
    rows = source[:limit]
    finals = stored_rows(run_dir / "final_results.jsonl")
    direct = stored_rows(run_dir / "direct_results.jsonl")
    search = stored_rows(run_dir / "search_results.jsonl")
    judged = stored_rows(run_dir / "joint_judge.jsonl")
    paired = [row for row in rows if judged.get(str(row["id"]), {}).get("status") == "complete"
              and explanation_set(row, finals.get(str(row["id"]), {}), direct.get(str(row["id"]), {})) is not None]
    paired_ids = {str(row["id"]) for row in paired}
    usage, budget = token_report(settings, run_dir, rows, paired_ids, manifest)
    scores, comparisons = {}, {}
    for method in METHODS:
        scores[method] = {metric: mean(judged[str(row["id"])]["scores"][method][metric] for row in paired)
                          if paired else None for metric in DIMENSIONS}
        scores[method]["mean_words"] = mean(judged[str(row["id"])]["word_counts"][method] for row in paired) if paired else None
    for method in (MATCHED, UNMATCHED, DIRECT):
        comparisons[method] = {}
        for metric in DIMENSIONS:
            deltas = [judged[str(row["id"])]["scores"]["R_star_final"][metric]
                      - judged[str(row["id"])]["scores"][method][metric] for row in paired]
            comparisons[method][metric] = paired_summary(deltas, **settings["statistics"])
    rounds = settings["search"]["refine_rounds"]
    label = settings["search"].get("refinement_label", "Self-Refine")
    matched_label = f"{label} R={rounds} / length-targeted"
    unmatched_label = f"{label} R={rounds} / unconstrained"
    complete_search = [item for row in rows if (item := search.get(str(row["id"]), {})).get("status") == "complete"]
    length_match = {}
    for method in (MATCHED, UNMATCHED, DIRECT):
        ratios = [judged[str(row["id"])]["word_counts"][method]
                  / word_count(row[settings["length_reference"]]) for row in paired]
        length_match[method] = {"mean_actual_to_reference_word_ratio": mean(ratios) if ratios else None,
                                "within_10_percent_n": sum(abs(ratio - 1) <= 0.1 for ratio in ratios)}
    result = {
        "design": manifest["design"], "search_settings": settings["search"], "source_planned": limit,
        "search_complete": len(complete_search),
        "refine_complete": usage[MATCHED]["complete_n"], "unmatched_complete": usage[UNMATCHED]["complete_n"],
        "direct_complete": usage[DIRECT]["complete_n"], "jointly_judged_n": len(paired),
        "method_labels": [["R_star_final", "R* (frozen)"], [MATCHED, matched_label],
                          [UNMATCHED, unmatched_label], [DIRECT, "Direct / length-matched"]],
        "scores": scores, "R_star_minus_baseline": comparisons, "generation_usage": usage,
        "length_match": length_match,
        "refinement_activity": summarize_activity(rows, search, paired_ids, run_dir),
        "incomplete_ids": [str(row["id"]) for row in rows if str(row["id"]) not in paired_ids],
        "failure_counts": {
            "search": sum(search.get(str(row["id"]), {}).get("status") == "failed" for row in rows),
            "final_variants": sum(variant.get("status") == "failed" for row in rows
                                  for variant in finals.get(str(row["id"]), {}).get("variants", {}).values()),
            "direct": sum(direct.get(str(row["id"]), {}).get("status") == "failed" for row in rows),
            "judge": sum(judged.get(str(row["id"]), {}).get("status") == "failed" for row in rows),
        },
        "budget_match": budget,
        "expected_calls": {"per_final_arm": 2 + 2 * rounds,
                           "combined_generation": 4 + 2 * rounds,
                           "note": "Includes initial, feedback/revision pairs, final writes, and direct; excludes retries and judge"},
        "caveats": ["A fixed decoding temperature does not guarantee deterministic remote responses.",
                    "Total tokens include cached equivalents; actual API tokens are separately reported.",
                    "Combined generation counts the shared prefix once; per-arm totals each include it. Judge tokens are excluded from the generation budget.",
                    "Budget matching is measured, not guaranteed by refinement count. Pilot round suggestions do not use evaluation scores.",
                    "Local-revision prompts restrict edits and must not be described as unrestricted reasoning self-improvement.",
                    "Frozen R* was generated through a relay; new controls use the configured endpoint."]}
    write_json(run_dir / "summary.json", result)
    (run_dir / "results_table.md").write_text(render_result_table(result), encoding="utf-8")
    return result


def run_all(settings: dict[str, Any], run_dir: Path, source: list[dict[str, Any]], limit: int,
            llm: CandidateClient, manifest: dict[str, Any]) -> dict[str, Any]:
    search_stage(settings, run_dir, source, limit, llm, manifest)
    final_stage(settings, run_dir, source, limit, llm)
    direct_stage(settings, run_dir, source, limit, llm)
    judge_stage(settings, run_dir, source, limit, llm)
    return summarize(settings, run_dir, source, limit, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("all", "prepare", "search", "finals", "direct", "judge", "calibrate", "summarize", "merge_cache"))
    parser.add_argument("--config", default="experiments/candidate_controls/config.yaml")
    parser.add_argument("--run-name")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--refine-rounds", type=int)
    args = parser.parse_args()
    if args.run_name is not None and (Path(args.run_name).name != args.run_name or args.run_name in (".", "..")):
        parser.error("--run-name must be a single folder name")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = project_path(args.config)
    settings = read_yaml(config)
    settings["config_file"] = str(config)
    if args.refine_rounds is not None:
        settings["search"]["refine_rounds"] = args.refine_rounds
    validate_settings(settings)
    if args.stage == "merge_cache":
        report = merge_run_caches(project_path(settings["output_root"]),
                                  project_path(settings.get("cache_dir", "experiments/candidate_controls/cache")))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    source = source_rows(settings)
    limit = len(source) if args.limit is None else args.limit
    if not 1 <= limit <= len(source):
        parser.error(f"--limit must be between 1 and {len(source)}")
    name = args.run_name or f"en_self_refine_r{settings['search']['refine_rounds']}"
    run_dir = project_path(settings["output_root"]) / name
    if args.stage not in {"all", "prepare"} and not (run_dir / "manifest.json").exists():
        raise FileNotFoundError("Run --stage prepare or --stage all first")
    manifest = prepare(settings, run_dir, source)
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    LOGGER.info("Run directory: %s; instances: %d; fixed revision rounds: %d", run_dir, limit, settings["search"]["refine_rounds"])
    if args.stage == "prepare":
        print(json.dumps({"run_dir": str(run_dir),
                          "refine_rounds": settings["search"]["refine_rounds"],
                          "budget_reference": manifest["budget_reference"]}, indent=2))
        return
    if args.stage == "calibrate":
        _, budget = token_report(settings, run_dir, source[:limit], set(), manifest)
        print(json.dumps(budget, indent=2))
        return
    if args.stage == "summarize":
        result = summarize(settings, run_dir, source, limit, manifest)
    else:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set; refusing paid model calls")
        llm = make_client(settings, run_dir)
        if args.stage == "all":
            result = run_all(settings, run_dir, source, limit, llm, manifest)
        else:
            if args.stage == "search":
                search_stage(settings, run_dir, source, limit, llm, manifest)
            elif args.stage == "finals":
                final_stage(settings, run_dir, source, limit, llm)
            elif args.stage == "direct":
                direct_stage(settings, run_dir, source, limit, llm)
            else:
                judge_stage(settings, run_dir, source, limit, llm)
            return
    print(render_result_table(result))
    print(f"Saved: {run_dir / 'results_table.md'}")
    if args.stage == "all" and result["jointly_judged_n"] < limit:
        LOGGER.error("Incomplete comparison: %d/%d instances judged; see summary.json and validation_errors.jsonl",
                     result["jointly_judged_n"], limit)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

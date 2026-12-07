"""Frozen-artifact replay. No model clients, gold annotations, or core imports."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from statistics import fmean

import numpy as np


DIMENSIONS = ("importance", "sufficiency", "connectivity", "non_redundancy", "conciseness")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label}: expected a finite number")
    return float(value)


def weights(value):
    if isinstance(value, dict):
        if set(value) != set(DIMENSIONS):
            raise ValueError("Weight keys must be exactly the five documented dimensions")
        value = [value[key] for key in DIMENSIONS]
    if not isinstance(value, (list, tuple)) or len(value) != len(DIMENSIONS):
        raise ValueError("Expected five weights")
    result = [finite_number(v, "weight") for v in value]
    if min(result) < 0 or sum(result) <= 0:
        raise ValueError("Weights must be nonnegative with a positive sum")
    return tuple(v / sum(result) for v in result)


def utility(scores, vector):
    # Match the historical scalar Python implementation and its six-decimal rounding.
    return round(sum(vector[i] * scores[key] for i, key in enumerate(DIMENSIONS)), 6)


def rank(candidate, scores, vector):
    return (utility(scores, vector), *[scores[key] for key in (
        "sufficiency", "connectivity", "importance", "non_redundancy", "conciseness")],
        -candidate["predicate_count"])


def choose(candidates, scores, order, vector):
    # max returns the first item on an exact tie: preserve saved pool order.
    return max(order, key=lambda cid: rank(candidates[cid], scores[cid], vector))


def top_two(candidates, scores, order, vector):
    ranked = sorted(order, key=lambda cid: rank(candidates[cid], scores[cid], vector), reverse=True)
    result, seen = [], set()
    for cid in ranked:
        signature = tuple(sorted(candidates[cid]["selected_source_ids"]))
        if signature not in seen:
            result.append(cid)
            seen.add(signature)
        if len(result) == 2:
            return result
    for cid in ranked:
        if cid not in result:
            result.append(cid)
        if len(result) == 2:
            return result
    raise ValueError("At least two initial candidates are required")


def source_jaccard(first, second):
    first, second = set(first), set(second)
    return len(first & second) / len(first | second) if first | second else 1.0


def semantic_signature(predicates):
    # This is exact canonical graph identity, NOT semantic equivalence or LLM matching.
    by_id = {p["id"]: p for p in predicates}
    if len(by_id) != len(predicates):
        raise ValueError("Duplicate semantic predicate IDs")
    visited, active = set(), set()
    def visit(key):
        if key not in by_id:
            raise ValueError(f"Unknown semantic dependency: {key}")
        if key in active:
            raise ValueError("Cyclic semantic dependencies")
        if key in visited:
            return
        active.add(key)
        for parent in by_id[key].get("depends_on", []):
            visit(parent)
        active.remove(key)
        visited.add(key)
    for key in by_id:
        visit(key)
    records = []
    for predicate in predicates:
        parents = []
        for parent in predicate.get("depends_on", []):
            if parent not in by_id:
                raise ValueError(f"Unknown semantic dependency: {parent}")
            parents.append(sorted(by_id[parent]["metadata"]["provenance_ids"]))
        records.append({"type": predicate["type"], "content": predicate["content"],
                        "source_ids": sorted(predicate["metadata"]["provenance_ids"]),
                        "parents_source_ids": sorted(parents)})
    return digest(sorted(records, key=lambda p: json.dumps(p, sort_keys=True)))


@dataclass
class Record:
    id: str
    line: int
    row_sha256: str
    raw_count: int
    prepared_count: int
    candidates: dict
    final_scores: dict
    final_order: list
    selection_pool: list
    screening_scores: dict
    initial_order: list
    saved_top_two: list
    baseline_id: str
    saved_gate: dict
    gate_protocol: str | None

    def snapshot(self):
        return self.__dict__


def validate_record(row, line, baseline):
    name = row.get("id")
    if not isinstance(name, str) or not name:
        raise ValueError("Missing instance ID")
    if row.get("execution", {}).get("success") is not True:
        raise ValueError("Eligible row has unsuccessful execution")
    if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("question", "R_A", "R_star")):
        raise ValueError("Eligible row lacks task or explanation")
    artifact = row.get("predicate_distillation_artifacts") or {}
    if artifact.get("status") != "complete" or artifact.get("strategy") != "set_level_best_of_k":
        raise ValueError("Missing complete best-of-K artifacts")
    if any(abs(a - b) > 1e-10 for a, b in zip(weights(artifact["weights"]), baseline)):
        raise ValueError("Saved baseline weights differ from configured baseline")
    entries = artifact["candidates"]
    candidates = {c["candidate_id"]: c for c in entries}
    if len(candidates) != len(entries) or len(candidates) < 3:
        raise ValueError("Duplicate or insufficient candidates")
    raw = row["raw_predicates"]
    raw_ids = {p["id"] for p in raw}
    if len(raw_ids) != len(raw) or not raw_ids:
        raise ValueError("Invalid raw predicate IDs")
    universe = None
    for candidate in entries:
        predicates = candidate["semantic_predicates"]
        if not predicates or candidate["predicate_count"] != len(predicates):
            raise ValueError("Invalid candidate predicate count")
        used = []
        for predicate in predicates:
            provenance = predicate.get("metadata", {}).get("provenance_ids")
            if not isinstance(provenance, list) or not provenance or any(not isinstance(p, str) for p in provenance):
                raise ValueError("Missing or invalid candidate provenance")
            used.extend(provenance)
        if len(used) != len(set(used)):
            raise ValueError("Duplicate source provenance within a candidate")
        selected, omitted = candidate["selected_source_ids"], candidate["omitted_source_ids"]
        if (len(selected) != len(set(selected)) or len(omitted) != len(set(omitted))
                or set(used) != set(selected) or set(selected) & set(omitted)):
            raise ValueError("Selected/omitted provenance partition is inconsistent")
        current = set(selected) | set(omitted)
        if universe is None:
            universe = current
        if current != universe or not current <= raw_ids:
            raise ValueError("Candidate source universes differ or use non-raw IDs")
        semantic_signature(predicates)
    if len(universe) != artifact["source_predicate_count"]:
        raise ValueError("Prepared source count does not match provenance universe")
    final = artifact["final_evaluation"]
    order = final["candidate_order"]
    if len(order) != len(candidates) or set(order) != set(candidates):
        raise ValueError("Invalid saved final candidate order")
    scores = final["scores"]
    initial = [c["candidate_id"] for c in entries if c["perspective"] != "set_level_refinement"]
    if len(initial) != len(entries) - 1:
        raise ValueError("Expected one frozen refinement candidate")
    screening = artifact["screening_summary"]
    if set(scores) != set(candidates) or set(screening) != set(initial):
        raise ValueError("Incomplete evaluator score matrices")
    for matrix in (scores, screening):
        for cid, score in matrix.items():
            for dimension in DIMENSIONS:
                value = finite_number(score.get(dimension), f"{cid}/{dimension}")
                if not 0 <= value <= 100:
                    raise ValueError("Criterion score outside [0,100]")
            if abs(finite_number(score.get("utility"), "saved utility") - utility(score, baseline)) > 1e-5:
                raise ValueError("Saved utility cannot be reproduced")
    gate = artifact.get("final_selection_gate") or {}
    pool = gate.get("selection_pool_candidate_ids")
    if (not isinstance(pool, list) or not pool or len(pool) != len(set(pool))
            or any(cid not in candidates for cid in pool)
            or pool != [cid for cid in order if cid in pool]):
        raise ValueError("Missing or inconsistent saved selection pool/order")
    selected = artifact["selected_candidate_id"]
    if selected not in pool or choose(candidates, scores, pool, baseline) != selected:
        raise ValueError("Original final selection fails baseline replay")
    if candidates[selected]["semantic_predicates"] != row.get("essential_predicates"):
        raise ValueError("Saved Pess differs from the selected candidate")
    saved_top = artifact["refinement_input_candidate_ids"]
    if top_two(candidates, screening, initial, baseline) != saved_top:
        raise ValueError("Original refinement inputs fail baseline replay")
    return Record(name, line, digest(row), len(raw), len(universe), candidates, scores, order, pool,
                  screening, initial, saved_top, selected, gate, artifact.get("selection_gate_protocol"))


def load_source(file, baseline, expected_n, limit=None):
    if isinstance(expected_n, bool) or expected_n < 1:
        raise ValueError("expected_n must be positive")
    data = file.read_bytes()
    records, excluded, failures = [], [], []
    seen = set()
    for line, text in enumerate(data.decode("utf-8").splitlines(), 1):
        if not text.strip():
            continue
        row = json.loads(text)
        if row.get("statistics_eligible") is not True:
            excluded.append({"line": line, "id": row.get("id"),
                             "reason": row.get("skip_reason") or "source marks row ineligible"})
            continue
        try:
            if row.get("id") in seen:
                raise ValueError("Duplicate eligible instance ID")
            seen.add(row.get("id"))
            records.append(validate_record(row, line, baseline))
        except (ValueError, KeyError, TypeError) as exc:
            failures.append({"line": line, "id": row.get("id"), "error": str(exc)})
    audit = {"source_file": str(file), "source_file_sha256": hashlib.sha256(data).hexdigest(),
             "excluded_source_rows": excluded, "eligible_artifact_failures": failures,
             "valid_eligible_records": len(records), "expected_n": expected_n,
             "baseline_final_replay_matches": len(records),
             "baseline_refinement_input_replay_matches": len(records),
             "gate_protocol_counts": dict(Counter(r.gate_protocol or "not_saved" for r in records)),
             "gate_policy": "Use the historical saved selection pool; never reconstruct old diagnostic labels with current code",
             "rule": "utility rounded to 6 decimals, then sufficiency/connectivity/importance/non_redundancy/conciseness, smaller predicate count, saved order",
             "gold_used": False, "api_calls": 0}
    if failures or len(records) != expected_n:
        audit["status"] = "failed"
        return [], audit
    if limit is not None and (limit < 1 or limit > expected_n):
        raise ValueError("--limit must lie between 1 and expected_n")
    records = records[:limit] if limit else records
    audit.update(status="passed", analysis_n=len(records), instance_ids=[r.id for r in records])
    return records, audit


def weight_schemes(settings):
    baseline = weights(settings["baseline_weights"])
    result, names = [], set()
    for item in settings["profiles"]:
        if item["name"] in names:
            raise ValueError("Duplicate profile name")
        names.add(item["name"])
        result.append({**item, "weights": weights(item["weights"]), "family": "primary"})
    if not any(s["name"] == "original" and s["weights"] == baseline for s in result):
        raise ValueError("Primary profiles must contain the original baseline")
    for index, dimension in enumerate(DIMENSIONS):
        for change in settings["one_factor_relative_changes"]:
            change = finite_number(change, "relative change")
            if change <= -1:
                raise ValueError("Relative perturbation must exceed -1")
            vector = list(baseline)
            vector[index] *= 1 + change
            name = f"{dimension}_{change:+.2f}"
            result.append({"name": name, "label": f"{dimension} {change:+.0%}",
                           "family": "one_factor", "weights": weights(vector)})
    count = int(settings["interpolation_steps"])
    if count < 2:
        raise ValueError("At least two interpolation steps required")
    profiles = {s["name"]: s for s in result if s["family"] == "primary"}
    first, last = profiles["reasoning_first"]["weights"], profiles["compression_first"]["weights"]
    for index, fraction in enumerate(np.linspace(0, 1, count)):
        result.append({"name": f"interpolation_{index:02d}", "label": f"Reasoning-to-compression t={fraction:.2f}",
                       "family": "interpolation", "fraction": float(fraction),
                       "weights": weights([(1-fraction)*a+fraction*b for a, b in zip(first, last)])})
    if len({s["name"] for s in result}) != len(result):
        raise ValueError("Duplicate scheme names")
    return result


def evaluate(record, vector):
    winner = choose(record.candidates, record.final_scores, record.selection_pool, vector)
    original = record.candidates[record.baseline_id]
    candidate = record.candidates[winner]
    top = top_two(record.candidates, record.screening_scores, record.initial_order, vector)
    ranked = sorted(record.selection_pool,
                    key=lambda cid: rank(record.candidates[cid], record.final_scores[cid], vector), reverse=True)
    best = utility(record.final_scores[ranked[0]], vector)
    margin = best - utility(record.final_scores[ranked[1]], vector) if len(ranked) > 1 else None
    return {
        "id": record.id, "baseline_candidate_id": record.baseline_id, "selected_candidate_id": winner,
        "selected_perspective": candidate["perspective"], "winner_changed": winner != record.baseline_id,
        "same_source_set": set(candidate["selected_source_ids"]) == set(original["selected_source_ids"]),
        "same_exact_semantic_graph": semantic_signature(candidate["semantic_predicates"]) == semantic_signature(original["semantic_predicates"]),
        "source_jaccard": source_jaccard(candidate["selected_source_ids"], original["selected_source_ids"]),
        "raw_record_count": record.raw_count, "prepared_record_count": record.prepared_count,
        "predicate_count": candidate["predicate_count"],
        "predicate_count_delta": candidate["predicate_count"] - original["predicate_count"],
        "size_ratio_full_raw": candidate["predicate_count"] / record.raw_count,
        "size_ratio_prepared": candidate["predicate_count"] / record.prepared_count,
        "selected_source_ids": candidate["selected_source_ids"],
        "source_ids_added": sorted(set(candidate["selected_source_ids"]) - set(original["selected_source_ids"])),
        "source_ids_removed": sorted(set(original["selected_source_ids"]) - set(candidate["selected_source_ids"])),
        "selected_source_count": len(candidate["selected_source_ids"]),
        "screening_top_two": top, "saved_screening_top_two": record.saved_top_two,
        "screening_order_changed": top != record.saved_top_two,
        "screening_pair_changed": set(top) != set(record.saved_top_two),
        "requires_refinement_regeneration_for_end_to_end_claim": top != record.saved_top_two,
        "utility_under_this_weight": best, "utility_margin": margin,
        "top_utility_tie_count": sum(abs(utility(record.final_scores[cid], vector) - best) < 1e-9 for cid in ranked),
        "selection_pool_size": len(ranked),
        "selected_criterion_scores": {key: record.final_scores[winner][key] for key in DIMENSIONS},
    }


def mean_ci(values, draws):
    array = np.asarray(values, dtype=float)
    means = array[draws].mean(axis=1)
    return {"mean": float(array.mean()), "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])]}


def aggregate(per_instance, draws):
    fields = ("winner_changed", "same_source_set", "same_exact_semantic_graph", "source_jaccard",
              "predicate_count", "predicate_count_delta", "size_ratio_full_raw", "size_ratio_prepared",
              "screening_order_changed", "screening_pair_changed")
    summary = {key: mean_ci([row[key] for row in per_instance], draws) for key in fields}
    summary.update(n=len(per_instance), selected_candidate_counts=dict(Counter(r["selected_candidate_id"] for r in per_instance)),
                   selected_perspective_counts=dict(Counter(r["selected_perspective"] for r in per_instance)),
                   tied_utility_instances=sum(r["top_utility_tie_count"] > 1 for r in per_instance),
                   selected_mean_criterion_scores={key: fmean(r["selected_criterion_scores"][key] for r in per_instance) for key in DIMENSIONS})
    return summary


def simulate(records, matrix):
    """Vectorized fixed-pool selections; draws are weight vectors, not new LLM outputs."""
    matrix = np.asarray(matrix, dtype=float)
    metrics = {key: np.zeros(len(matrix), dtype=float) for key in ("winner_changed", "source_jaccard", "size_ratio_full_raw", "predicate_count")}
    instances = []
    for record in records:
        tie_order = sorted(record.selection_pool,
                           key=lambda cid: rank(record.candidates[cid], record.final_scores[cid], (0, 0, 0, 0, 0)), reverse=True)
        scores = np.array([[record.final_scores[cid][key] for key in DIMENSIONS] for cid in tie_order])
        objectives = np.round(matrix @ scores.T, 6)
        chosen = objectives.argmax(axis=1)
        baseline_index = tie_order.index(record.baseline_id)
        original = record.candidates[record.baseline_id]
        jaccards = np.array([source_jaccard(record.candidates[cid]["selected_source_ids"], original["selected_source_ids"]) for cid in tie_order])
        sizes = np.array([record.candidates[cid]["predicate_count"] for cid in tie_order], dtype=float)
        changed = chosen != baseline_index
        metrics["winner_changed"] += changed
        metrics["source_jaccard"] += jaccards[chosen]
        metrics["size_ratio_full_raw"] += sizes[chosen] / record.raw_count
        metrics["predicate_count"] += sizes[chosen]
        instances.append({"id": record.id, "winner_change_frequency": float(changed.mean()),
                          "mean_source_jaccard": float(jaccards[chosen].mean()),
                          "selected_candidate_frequencies": {cid: float(np.mean(chosen == i)) for i, cid in enumerate(tie_order)}})
    return {key: value / len(records) for key, value in metrics.items()}, instances


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "sd": float(values.std()), "min": float(values.min()),
            "p05": float(np.quantile(values, .05)), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95)), "max": float(values.max())}


def random_families(settings, baseline):
    cfg, seed = settings["random_sensitivity"], int(settings["statistics"]["seed"])
    rng = np.random.default_rng(seed + 1)
    count = int(cfg["draws_per_radius"])
    global_count = int(cfg["global_draws"])
    if min(count, global_count) < 1:
        raise ValueError("Random weight draw counts must be positive")
    for radius in cfg["relative_radii"]:
        radius = finite_number(radius, "relative radius")
        if not 0 < radius < 1:
            raise ValueError("Local relative jitter radius must lie strictly between 0 and 1")
        matrix = np.asarray(baseline) * rng.uniform(1-radius, 1+radius, size=(count, 5))
        matrix /= matrix.sum(axis=1, keepdims=True)
        yield f"local_{radius:.2f}", matrix, {"kind": "independent multiplicative jitter then normalization", "radius": radius}
    alpha = finite_number(cfg["global_dirichlet_alpha"], "Dirichlet alpha")
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be positive")
    yield "global_simplex", rng.dirichlet(np.full(5, alpha), global_count), {"kind": "broad simplex stress test, not a deployment prior", "alpha": alpha}


def grid_weights(settings):
    cfg = settings["grid"]
    importance = finite_number(cfg["fixed_importance"], "fixed importance")
    step = finite_number(cfg["step"], "grid step")
    if not 0 <= importance < 1 or not 0 < step <= 1-importance:
        raise ValueError("Invalid grid bounds")
    result = []
    for reasoning in np.arange(0, 1-importance+step/2, step):
        for conciseness in np.arange(0, 1-importance+step/2, step):
            non_redundancy = 1-importance-reasoning-conciseness
            if non_redundancy < -1e-9:
                continue
            vector = weights([importance, reasoning/2, reasoning/2, max(0, non_redundancy), conciseness])
            result.append({"reasoning_mass": float(reasoning), "conciseness": float(conciseness), "weights": vector})
    return result

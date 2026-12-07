"""Read-only selection replay; no new candidate, evaluator, or gold-model calls."""

from __future__ import annotations

from copy import deepcopy

from experiments import review_utils as shared
from experiments.weight_sensitivity.core import validate_record, weights
from src.predicates.predicate import Predicate
from src.predicates.set_level_optimizer import CandidateSet, _candidate_rank, _selection_gate


METHODS = ("full", "one_pass", "without_refinement")
DISPLAY = {"full": "R* (complete selection)", "one_pass": "One-pass abstraction",
           "without_refinement": "Best-of-K without refinement"}
REQUIRED_DIAGNOSTICS = ("task_conflict", "missing_bridge_source_ids", "unsupported_claims", "redundant_groups")


def select_conditions(row):
    artifact = row["predicate_distillation_artifacts"]
    # This checks the saved winner, tie-breaking, graph/provenance consistency, and Pess.
    record = validate_record(row, 0, weights(artifact["weights"]))
    candidates = record.candidates
    if candidates.get("c0", {}).get("perspective") != "balanced_one_shot":
        raise ValueError(f"{row['id']}: c0 is not the original one-pass abstraction")
    initial = []
    for cid in record.initial_order:
        score = record.screening_scores[cid]
        if any(key not in score for key in REQUIRED_DIAGNOSTICS):
            raise ValueError(f"{row['id']}: missing saved screening diagnostics for {cid}")
        if not isinstance(score["task_conflict"], bool) or any(
                not isinstance(score[key], list) for key in REQUIRED_DIAGNOSTICS[1:]):
            raise ValueError(f"{row['id']}: malformed saved screening diagnostics")
        initial.append(CandidateSet(cid, candidates[cid]["perspective"],
                                    [Predicate(**p) for p in candidates[cid]["semantic_predicates"]]))
    pool, tier, grounded, conflict_free = _selection_gate(initial, record.screening_scores)
    winner = max(pool, key=lambda c: _candidate_rank(c, record.screening_scores[c.candidate_id]))
    selected = {"full": record.baseline_id, "one_pass": "c0", "without_refinement": winner.candidate_id}
    result = {method: {"candidate_id": cid, **deepcopy(candidates[cid])} for method, cid in selected.items()}
    result["without_refinement"]["selection_audit"] = {
        "score_source": "screening_summary_before_refinement",
        "initial_order": record.initial_order,
        "selection_pool": [c.candidate_id for c in pool], "gate_tier": tier,
        "grounded_ids": [c.candidate_id for c in grounded],
        "conflict_free_ids": [c.candidate_id for c in conflict_free],
        "scores": deepcopy(record.screening_scores),
    }
    result["full"]["selection_audit"] = {
        "score_source": "saved_final_evaluation", "saved_gate": deepcopy(record.saved_gate),
        "gate_protocol": record.gate_protocol or "not_saved",
        "policy": "Replay saved final pool and winner; do not retrofit historical missing diagnostics",
    }
    result["one_pass"]["selection_audit"] = {"policy": "Always c0, irrespective of its score or the final winner"}
    return result


def load_source(settings):
    rows = shared.rows(shared.path(settings["source_results"]))
    size = int(settings["source_size"])
    eligible = [row for row in rows if row.get("statistics_eligible") is True]
    if size < 1 or len(eligible) != size:
        raise ValueError(f"Expected exactly {size} eligible records; found {len(eligible)}")
    ids = [row.get("id") for row in eligible]
    if len(set(ids)) != size or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError("Missing or duplicate source IDs")
    selections = {}
    for row in eligible:
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ("question", "R_A", "R_B", "R_C")):
            raise ValueError(f"Missing frozen generation inputs: {row['id']}")
        if "answer" not in row.get("execution", {}):
            raise ValueError(f"Missing executed answer: {row['id']}")
        selections[row["id"]] = select_conditions(row)
    audit = {"source_rows": len(rows), "eligible_rows": size,
             "excluded_source_ids": [row.get("id") for row in rows if row.get("statistics_eligible") is not True],
             "source_ids": ids, "full_winner_replay_matches": size,
             "no_new_upstream_api_calls": True, "gold_used_for_selection": False}
    return eligible, selections, audit


def generation_inputs(row):
    # No gold, code, specification, historical plan, or historical final explanation.
    import json
    answer = row["execution"]["answer"]
    return {"question": row["question"], **{k: row[k] for k in ("R_A", "R_B", "R_C")},
            "runtime_answer": "not provided" if answer is None or answer == "" else json.dumps(answer, ensure_ascii=False)}

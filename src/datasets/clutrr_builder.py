import ast
import csv
from pathlib import Path
from typing import Any

from src.datasets.formatting import format_clutrr_kinship_question
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.utils.io import write_jsonl


Relation = tuple[str, str, str]


def clutrr_gold_predicates(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert an official CLUTRR proof_state into target-relevant P_gold."""
    query = _literal(row.get("query"), tuple, "query")
    if len(query) != 2:
        raise ValueError("CLUTRR query must contain two people")
    target: Relation = (str(query[0]), str(row.get("target") or "").strip(), str(query[1]))
    if not target[1]:
        raise ValueError("CLUTRR row has no target relation")

    proof_state = _literal(row.get("proof_state"), list, "proof_state")
    derivations: dict[Relation, list[Relation]] = {}
    for block in proof_state:
        if not isinstance(block, dict) or len(block) != 1:
            raise ValueError("CLUTRR proof_state blocks must be singleton mappings")
        conclusion, parents = next(iter(block.items()))
        conclusion = _relation(conclusion)
        if not isinstance(parents, list) or len(parents) != 2:
            raise ValueError(f"CLUTRR derivation for {conclusion} must have two parents")
        derivations[conclusion] = [_relation(parent) for parent in parents]
    if target not in derivations:
        raise ValueError(f"CLUTRR target is absent from proof_state: {target}")

    leaves: list[Relation] = []
    inference_order: list[Relation] = []
    visiting: set[Relation] = set()
    visited: set[Relation] = set()

    def visit(relation: Relation) -> None:
        if relation in visited:
            return
        if relation in visiting:
            raise ValueError("CLUTRR proof_state contains a cycle")
        if relation not in derivations:
            if relation not in leaves:
                leaves.append(relation)
            visited.add(relation)
            return
        visiting.add(relation)
        for parent in derivations[relation]:
            visit(parent)
        visiting.remove(relation)
        visited.add(relation)
        inference_order.append(relation)

    visit(target)
    relation_steps: dict[Relation, int] = {}
    predicates: list[dict[str, Any]] = []
    reasoning: list[str] = []
    for relation in leaves:
        step_index = len(predicates) + 1
        relation_steps[relation] = step_index
        text = _relation_text(relation)
        predicates.append(
            {
                "type": "gold_kinship_premise",
                "content": text,
                "metadata": {
                    "derived_from": "official_clutrr_proof_state",
                    "step_index": step_index,
                    "subject": relation[0],
                    "relation": relation[1],
                    "object": relation[2],
                    "source_text": text,
                },
            }
        )
        reasoning.append(text)

    for relation in inference_order:
        parents = derivations[relation]
        step_index = len(predicates) + 1
        relation_steps[relation] = step_index
        conclusion = _relation_text(relation)
        predicates.append(
            {
                "type": "gold_kinship_inference",
                "content": conclusion,
                "metadata": {
                    "derived_from": "official_clutrr_proof_state",
                    "step_index": step_index,
                    "subject": relation[0],
                    "relation": relation[1],
                    "object": relation[2],
                    "parent_step_indices": [relation_steps[parent] for parent in parents],
                    "premises": [_relation_text(parent) for parent in parents],
                    "conclusion_text": conclusion,
                },
            }
        )
        reasoning.append(conclusion)
    return predicates, reasoning


def build_clutrr_8to10_hard(raw_dir: Path, output: Path, limit: int = 100) -> int:
    """Build an interleaved hard set from the official k=8,9,10 test files."""
    hop_order = [10, 9, 8]
    quotas = {10: (limit + 2) // 3, 9: (limit + 1) // 3, 8: limit // 3}
    buckets: dict[int, list[dict[str, Any]]] = {hop: [] for hop in hop_order}
    seen_ids: set[str] = set()

    for hop in hop_order:
        source = raw_dir / f"1.{hop}_test.csv"
        if not source.exists():
            raise FileNotFoundError(f"Missing official CLUTRR file: {source}")
        with source.open(encoding="utf-8", newline="") as handle:
            for source_index, raw in enumerate(csv.DictReader(handle)):
                source_id = str(raw.get("id") or "").strip()
                if not source_id or source_id in seen_ids:
                    raise ValueError(f"Missing or duplicate CLUTRR id in {source}: {source_id}")
                seen_ids.add(source_id)
                query = _literal(raw.get("query"), tuple, "query")
                predicates, reasoning = clutrr_gold_predicates(raw)
                canonical = build_p_gold_from_raw(
                    "clutrr_8to10_hard", predicates, raw.get("target")
                )
                if len(canonical) != 2 * hop - 1:
                    continue
                buckets[hop].append(
                    {
                        "id": f"clutrr_k{hop}_{source_id}",
                        "dataset": "clutrr_8to10_hard",
                        "question": format_clutrr_kinship_question(
                            str(raw.get("story") or ""), (str(query[0]), str(query[1]))
                        ),
                        "choices": None,
                        "gold_answer": str(raw.get("target") or "").strip(),
                        "gold_reasoning": reasoning,
                        "gold_predicates": predicates,
                        "metadata": {
                            "source_dataset": "clutrr",
                            "source_release": "data_089907f8",
                            "source_file": str(source.relative_to(output.parents[1])),
                            "source_split": "test",
                            "source_id": source_id,
                            "source_index": source_index,
                            "relation_hops": hop,
                            "p_gold_source": "official_clutrr_proof_state",
                            "gold_premise_count": hop,
                            "gold_inference_count": hop - 1,
                            "canonical_p_gold_count": len(canonical),
                            "proof_validated": True,
                            "predicate_eval_eligible": True,
                        },
                    }
                )
        if len(buckets[hop]) < quotas[hop]:
            raise ValueError(
                f"Only {len(buckets[hop])} CLUTRR k={hop} rows; requested {quotas[hop]}"
            )

    selected = []
    cursors = {hop: 0 for hop in hop_order}
    while len(selected) < limit:
        for hop in hop_order:
            if cursors[hop] >= quotas[hop]:
                continue
            row = buckets[hop][cursors[hop]]
            cursors[hop] += 1
            row["metadata"]["hard_selection"] = {
                "official_variant": "systematic_generalization_train_k2_k3",
                "allowed_test_hops": [8, 9, 10],
                "interleave_order": hop_order,
                "hop_quotas": quotas,
                "rank": len(selected) + 1,
            }
            selected.append(row)
            if len(selected) == limit:
                break
    write_jsonl(output, selected)
    return len(selected)


def _literal(value: Any, expected_type: type, field: str) -> Any:
    try:
        parsed = ast.literal_eval(str(value))
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid CLUTRR {field}: {value}") from exc
    if not isinstance(parsed, expected_type):
        raise ValueError(f"CLUTRR {field} must be {expected_type.__name__}")
    return parsed


def _relation(value: Any) -> Relation:
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError(f"Invalid CLUTRR relation tuple: {value}")
    return str(value[0]), str(value[1]), str(value[2])


def _relation_text(relation: Relation) -> str:
    subject, relation_name, obj = relation
    return f"The kinship relation of {obj} to {subject} is {relation_name}."

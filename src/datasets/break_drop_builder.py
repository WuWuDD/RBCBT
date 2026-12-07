import ast
import csv
import json
import re
from pathlib import Path
from typing import Any

from src.datasets.formatting import break_qdmr_gold_predicates, format_break_drop_question
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.utils.io import write_jsonl


_ADVANCED_OPERATORS = {
    "aggregate",
    "arithmetic",
    "comparative",
    "comparison",
    "superlative",
}


def build_break_drop_hard(raw_dir: Path, output: Path, limit: int = 500) -> int:
    """Join official BREAK QDMRs to DROP and rank reasoning-dense examples."""
    drop_index = _load_drop_index(raw_dir / "drop")
    candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    seen_ids: set[str] = set()

    source_order = 0
    for split in ("train", "dev"):
        source = raw_dir / "break" / f"{split}.csv"
        if not source.exists():
            raise FileNotFoundError(f"Missing official BREAK QDMR split: {source}")
        with source.open(newline="", encoding="utf-8") as handle:
            for source_index, raw in enumerate(csv.DictReader(handle)):
                source_order += 1
                break_id = str(raw.get("question_id") or "").strip()
                if not break_id.startswith(f"DROP_{split}_"):
                    continue
                if break_id in seen_ids:
                    raise ValueError(f"Duplicate BREAK question id: {break_id}")
                seen_ids.add(break_id)

                decomposition = _qdmr_steps(raw.get("decomposition"))
                operators = _qdmr_operators(raw.get("operators"))
                if len(decomposition) < 6 or len(decomposition) != len(operators):
                    continue
                if not _ADVANCED_OPERATORS.intersection(operators):
                    continue
                if not _has_valid_backward_references(decomposition):
                    continue
                if _has_duplicate_steps(decomposition):
                    continue

                query_id = break_id.rsplit("_", maxsplit=1)[-1]
                source_rows = drop_index.get((split, query_id), [])
                matches = [
                    item
                    for item in source_rows
                    if break_id == f"DROP_{split}_{item[0]}_{query_id}"
                    and _clean(item[2].get("question")).casefold()
                    == _clean(raw.get("question_text")).casefold()
                ]
                if not matches:
                    raise ValueError(f"BREAK row has no exact DROP match: {break_id}")
                if len(matches) > 1 and len(
                    {drop_answer_text(item[2].get("answer")) for item in matches}
                ) != 1:
                    raise ValueError(f"Ambiguous BREAK/DROP answer alignment: {break_id}")
                passage_id, passage, qa = matches[0]
                question = _clean(qa.get("question"))

                answer = drop_answer_text(qa.get("answer"))
                if not passage or not question or not answer:
                    continue
                source_predicates, reasoning = break_qdmr_gold_predicates(
                    decomposition,
                    operators,
                    answer,
                )
                canonical = build_p_gold_from_raw(
                    "break_drop_hard",
                    source_predicates,
                    answer,
                )
                if len(canonical) != len(decomposition) + 1:
                    raise ValueError(f"Unexpected BREAK-DROP P_gold size: {break_id}")
                if sum(item["metadata"]["is_final_answer"] for item in canonical) != 1:
                    raise ValueError(f"BREAK-DROP must have exactly one final answer: {break_id}")

                advanced_count = sum(operator in _ADVANCED_OPERATORS for operator in operators)
                normalized = {
                    "id": f"break_drop_{split}_{query_id}",
                    "dataset": "break_drop_hard",
                    "question": format_break_drop_question(passage, question),
                    "choices": None,
                    "gold_answer": answer,
                    "gold_reasoning": reasoning,
                    "gold_predicates": source_predicates,
                    "metadata": {
                        "source_dataset": "break_drop",
                        "source_split": split,
                        "source_id": break_id,
                        "drop_query_id": query_id,
                        "drop_passage_id": passage_id,
                        "source_index": source_index,
                        "qdmr_step_count": len(decomposition),
                        "qdmr_operator_count": len(operators),
                        "qdmr_operator_type_count": len(set(operators)),
                        "advanced_operator_count": advanced_count,
                        "p_gold_source": "official_break_qdmr_and_drop_answer",
                        "canonical_p_gold_count": len(canonical),
                        "qdmr_references_validated": True,
                        "break_drop_alignment_validated": True,
                        "predicate_eval_eligible": True,
                    },
                }
                rank_key = (
                    -len(decomposition),
                    -advanced_count,
                    -len(set(operators)),
                    -sum(len(step.split()) for step in decomposition),
                    source_order,
                )
                candidates.append((rank_key, normalized))

    candidates.sort(key=lambda item: item[0])
    if len(candidates) < limit:
        raise ValueError(
            f"Only {len(candidates)} validated BREAK-DROP hard candidates; requested {limit}"
        )

    selected = []
    for rank, (_, row) in enumerate(candidates[:limit], start=1):
        row["metadata"]["hard_selection"] = {
            "minimum_qdmr_steps": 6,
            "required_operator_groups": sorted(_ADVANCED_OPERATORS),
            "ranked_by": (
                "qdmr_steps_then_advanced_operators_then_operator_diversity_"
                "then_decomposition_length"
            ),
            "rank": rank,
            "candidate_pool_size": len(candidates),
        }
        selected.append(row)
    write_jsonl(output, selected)
    return len(selected)


def drop_answer_text(answer: Any) -> str:
    """Render one official DROP answer object without changing its values."""
    if not isinstance(answer, dict):
        return ""
    number = _clean(answer.get("number"))
    if number:
        return number
    date = answer.get("date") or {}
    if isinstance(date, dict):
        date_text = " ".join(
            value
            for value in (
                _clean(date.get("day")),
                _clean(date.get("month")),
                _clean(date.get("year")),
            )
            if value
        )
        if date_text:
            return date_text
    spans = [_clean(value) for value in (answer.get("spans") or []) if _clean(value)]
    return "; ".join(spans)


def _load_drop_index(
    drop_dir: Path,
) -> dict[tuple[str, str], list[tuple[str, str, dict[str, Any]]]]:
    index: dict[tuple[str, str], list[tuple[str, str, dict[str, Any]]]] = {}
    for split in ("train", "dev"):
        source = drop_dir / f"drop_dataset_{split}.json"
        if not source.exists():
            raise FileNotFoundError(f"Missing official DROP split: {source}")
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"DROP split must contain a JSON object: {source}")
        for passage_id, item in data.items():
            passage = _clean(item.get("passage"))
            for qa in item.get("qa_pairs") or []:
                query_id = _clean(qa.get("query_id"))
                key = (split, query_id)
                if not query_id:
                    raise ValueError(f"Missing DROP query id in {split}/{passage_id}")
                index.setdefault(key, []).append((str(passage_id), passage, qa))
    return index


def _qdmr_steps(value: Any) -> list[str]:
    return [
        re.sub(r"^return\s+", "", _clean(part), flags=re.IGNORECASE)
        for part in str(value or "").split(";")
        if _clean(part)
    ]


def _qdmr_operators(value: Any) -> list[str]:
    try:
        parsed = ast.literal_eval(str(value or ""))
    except (SyntaxError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [_clean(operator).lower() for operator in parsed if _clean(operator)]


def _has_valid_backward_references(steps: list[str]) -> bool:
    return all(
        1 <= int(reference) < step_index
        for step_index, step in enumerate(steps, start=1)
        for reference in re.findall(r"#(\d+)", step)
    )


def _has_duplicate_steps(steps: list[str]) -> bool:
    normalized = [re.sub(r"[^a-z0-9#]+", " ", step.casefold()).strip() for step in steps]
    return len(set(normalized)) != len(normalized)


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()

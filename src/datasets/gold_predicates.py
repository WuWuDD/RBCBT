import re
from typing import Any

from .base import DatasetInstance


P_GOLD_SCHEMA = "dataset_canonical_v1"


def effective_gold_predicates(
    instance: DatasetInstance,
    llm: Any | None = None,
    prompts: Any | None = None,
    cache_dir: str = "outputs/cache/gold_predicates",
) -> list[dict[str, Any]]:
    """Backward-compatible alias for the one-time P_gold preparation step."""
    del llm, prompts, cache_dir
    return build_p_gold(instance)


def build_p_gold(instance: DatasetInstance) -> list[dict[str, Any]]:
    """Build the single canonical P_gold artifact from dataset annotations."""
    return build_p_gold_from_raw(instance.dataset, instance.gold_predicates, instance.gold_answer)


def build_p_gold_from_raw(
    dataset: str,
    source_predicates: list[dict[str, Any]] | None,
    gold_answer: Any = None,
) -> list[dict[str, Any]]:
    """Dataset-specific proof canonicalization, called once before any evaluation."""
    if source_predicates and is_canonical_p_gold(source_predicates):
        return [dict(predicate) for predicate in (source_predicates or [])]
    units = canonical_gold_predicates(dataset, source_predicates, gold_answer=gold_answer, include_final_answer=True)
    return [
        {
            "id": unit["id"],
            "type": "gold_{}".format(unit["kind"]),
            "content": f"answer({unit['text']})" if unit["kind"] == "answer" else unit["text"],
            "metadata": {
                **dict(unit.get("metadata") or {}),
                "p_gold_schema": P_GOLD_SCHEMA,
                "p_gold_kind": unit["kind"],
                "is_final_answer": bool(unit["is_final_answer"]),
            },
        }
        for unit in units
    ]


def is_canonical_p_gold(predicates: list[dict[str, Any]] | None) -> bool:
    return all(
        isinstance(predicate, dict)
        and str((predicate.get("metadata") or {}).get("p_gold_schema") or "") == P_GOLD_SCHEMA
        for predicate in (predicates or [])
    )


def p_gold_source(predicates: list[dict[str, Any]] | None) -> str:
    for predicate in predicates or []:
        metadata = predicate.get("metadata") or {}
        source = metadata.get("derived_from") if isinstance(metadata, dict) else None
        if source:
            return str(source)
    return "none"


def canonical_gold_predicates(
    dataset: str,
    predicates: list[dict[str, Any]] | None,
    gold_answer: Any = None,
    include_final_answer: bool = True,
) -> list[dict[str, Any]]:
    """Create comparable, dataset-side gold units without using model outputs.

    Existing dataset loaders are responsible for constructing ``predicates`` from
    their official annotations. This function only resolves references, removes
    duplicate proof nodes, and marks the final conclusion for optional exclusion.
    """
    raw = [
        item
        for item in (predicates or [])
        if isinstance(item, dict) and _is_dataset_side_predicate(item)
    ]
    if not raw and gold_answer not in (None, ""):
        raw = [
            {
                "type": "gold_answer",
                "content": f"answer({gold_answer!r})",
                "metadata": {"answer": gold_answer, "derived_from": "dataset_gold_answer"},
            }
        ]

    normalized_dataset = str(dataset or "").strip().lower()
    if normalized_dataset in {"entailmentbank", "entailmentbank_hard"}:
        units = _canonical_entailmentbank(raw)
    elif normalized_dataset == "break_drop_hard":
        units = _canonical_break_drop(raw)
    else:
        units = _canonical_generic(raw)

    if not include_final_answer:
        units = [unit for unit in units if not unit["is_final_answer"]]
    for index, unit in enumerate(units, start=1):
        unit["id"] = f"g{index:04d}"
    return units


def _canonical_entailmentbank(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    inference_by_id: dict[str, dict[str, Any]] = {}
    inferences = []
    for item in raw:
        if str(item.get("type") or item.get("kind")) != "gold_proof_inference":
            continue
        metadata = dict(item.get("metadata") or {})
        text = _clean(
            metadata.get("conclusion_text")
            or metadata.get("source_text")
            or item.get("content")
            or item.get("text")
        )
        if not text:
            continue
        step = _step_value(metadata)
        inference = {"kind": "inference", "text": text, "step": step, "metadata": metadata}
        inferences.append(inference)
        conclusion_id = _clean(metadata.get("conclusion_id")).lower()
        if conclusion_id:
            inference_by_id[conclusion_id] = inference

    final_step = max((item["step"] for item in inferences if item["step"] is not None), default=None)
    units: list[dict[str, Any]] = []
    seen = set()
    for item in raw:
        if str(item.get("type") or item.get("kind")) != "gold_proof_premise":
            continue
        metadata = dict(item.get("metadata") or {})
        text = _clean(metadata.get("source_text") or item.get("content") or item.get("text"))
        if text.lower() in inference_by_id:
            continue
        _append_unique_unit(units, seen, "premise", text, False, metadata)
    for inference in inferences:
        _append_unique_unit(
            units,
            seen,
            "inference",
            inference["text"],
            final_step is not None and inference["step"] == final_step,
            inference["metadata"],
        )
    return units


def _canonical_break_drop(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep ordered QDMR units and use only the explicit DROP answer as final."""
    ordered = sorted(
        (
            item
            for item in raw
            if "inference" in str(item.get("type") or item.get("kind") or "").lower()
        ),
        key=lambda item: _step_value(dict(item.get("metadata") or {})) or 0,
    )
    units: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in ordered:
        metadata = dict(item.get("metadata") or {})
        text = _clean(
            metadata.get("conclusion_text")
            or metadata.get("source_text")
            or item.get("content")
        )
        _append_unique_unit(units, seen, "inference", text, False, metadata)
    for item in raw:
        item_type = str(item.get("type") or item.get("kind") or "").lower()
        if "answer" not in item_type:
            continue
        metadata = dict(item.get("metadata") or {})
        text = _clean(metadata.get("answer") or item.get("content") or item.get("text"))
        _append_unique_unit(units, seen, "answer", text, True, metadata)
    return units


def _canonical_generic(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    inference_steps = []
    inference_references: set[str] = set()
    for item in raw:
        item_type = str(item.get("type") or item.get("kind") or "")
        if "inference" not in item_type.lower():
            continue
        metadata = dict(item.get("metadata") or {})
        step = _step_value(metadata)
        if step is not None:
            inference_steps.append(step)
        reference = _reference_key(metadata.get("step_id") if metadata.get("step_id") is not None else metadata.get("step_index"))
        if reference:
            inference_references.add(reference)
    final_step = max(inference_steps) if inference_steps else None
    units: list[dict[str, Any]] = []
    seen = set()
    for item in raw:
        item_type = str(item.get("type") or item.get("kind") or "")
        metadata = dict(item.get("metadata") or {})
        kind = "inference" if "inference" in item_type.lower() else "premise"
        if "answer" in item_type.lower():
            kind = "answer"
        parent_reference = metadata.get("parent_reference")
        if parent_reference is None:
            parent_reference = metadata.get("parent_step_index")
        if (
            kind == "premise"
            and str(metadata.get("parent_kind") or "").lower() == "derived_step"
            and _reference_key(parent_reference) in inference_references
        ):
            continue
        text = _clean(
            metadata.get("conclusion_text")
            or metadata.get("source_text")
            or metadata.get("answer")
            or item.get("content")
            or item.get("text")
        )
        step = _step_value(metadata)
        is_final = kind == "answer" or (kind == "inference" and final_step is not None and step == final_step)
        _append_unique_unit(units, seen, kind, text, is_final, metadata)
    return units


def _append_unique_unit(
    units: list[dict[str, Any]],
    seen: set[tuple[str, str]],
    kind: str,
    text: str,
    is_final_answer: bool,
    metadata: dict[str, Any],
) -> None:
    cleaned = _clean(text)
    key = (kind, _normalize_text(cleaned))
    if not cleaned:
        return
    if key in seen:
        if is_final_answer:
            for unit in units:
                if (unit["kind"], _normalize_text(unit["text"])) == key:
                    unit["is_final_answer"] = True
                    unit["metadata"] = metadata
                    break
        return
    seen.add(key)
    units.append(
        {
            "id": "",
            "kind": kind,
            "text": cleaned,
            "is_final_answer": is_final_answer,
            "metadata": metadata,
        }
    )



def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _reference_key(value: Any) -> str:
    return str(value).strip().lower() if value is not None else ""


def _is_dataset_side_predicate(predicate: dict[str, Any]) -> bool:
    metadata = predicate.get("metadata") or {}
    source = metadata.get("derived_from") if isinstance(metadata, dict) else None
    return "llm" not in str(source or "").lower()


def _step_value(metadata: dict[str, Any]) -> int | None:
    indexed = _as_int(metadata.get("step_index"))
    if indexed is not None:
        return indexed
    match = re.search(r"(\d+)$", str(metadata.get("step_id") or ""))
    return int(match.group(1)) if match else None


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()

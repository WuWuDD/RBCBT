import json
import re
from pathlib import Path
from statistics import median
from typing import Any, Iterator

from src.datasets.formatting import (
    format_r4c_question,
    format_two_wiki_question,
    r4c_gold_predicates,
    two_wiki_gold_predicates,
)
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.utils.io import write_jsonl


def build_r4c_hard(raw_dir: Path, output: Path, limit: int = 100) -> int:
    """Build a proof-heavy R4C subset from three human derivations per question."""
    derivations: dict[str, list[Any]] = {}
    source_splits: dict[str, str] = {}
    sources = {
        "train": raw_dir / "train_derivations.json",
        "dev": raw_dir / "dev_derivations.json",
    }
    for split, source in sources.items():
        if not source.exists():
            raise FileNotFoundError(f"Missing official R4C derivations: {source}")
        split_rows = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(split_rows, dict):
            raise ValueError(f"R4C source must contain an id-to-references object: {source}")
        overlap = set(derivations).intersection(split_rows)
        if overlap:
            raise ValueError(f"Duplicate R4C ids across splits: {sorted(overlap)[:3]}")
        derivations.update(split_rows)
        source_splits.update({row_id: split for row_id in split_rows})

    eligible_ids = {
        row_id
        for row_id, references in derivations.items()
        if _valid_r4c_references(references) and median(len(reference) for reference in references) >= 4
    }
    hotpot_rows = {row["id"]: row for row in _iter_hotpot_rows(raw_dir, eligible_ids)}
    missing = sorted(eligible_ids - set(hotpot_rows))
    if missing:
        raise ValueError(f"Missing HotpotQA rows for {len(missing)} R4C ids, including {missing[:3]}")

    candidates = []
    for source_index, row_id in enumerate(sorted(eligible_ids)):
        row = hotpot_rows[row_id]
        references = derivations[row_id]
        reference_index = _select_r4c_reference(references)
        reference = references[reference_index]
        context = _hotpot_context(row)
        answer = str(row.get("answer") or "").strip()
        if not answer:
            raise ValueError(f"R4C row has no answer: {row_id}")
        source_predicates, reasoning_steps = r4c_gold_predicates(
            reference,
            context,
            answer,
            reference_index + 1,
        )
        canonical = build_p_gold_from_raw("r4c_hard", source_predicates, answer)
        if sum(item["metadata"]["is_final_answer"] for item in canonical) != 1:
            raise ValueError(f"Invalid R4C final predicate: {row_id}")
        if len(canonical) < 8:
            continue
        reference_lengths = [len(item) for item in references]
        normalized = {
            "id": f"r4c_{row_id}",
            "dataset": "r4c_hard",
            "question": format_r4c_question(context, str(row.get("question") or "")),
            "choices": None,
            "gold_answer": answer,
            "gold_reasoning": reasoning_steps,
            "gold_predicates": source_predicates,
            "metadata": {
                "source_dataset": "r4c_hotpotqa",
                "source_split": source_splits[row_id],
                "source_id": row_id,
                "hotpot_type": row.get("type"),
                "hotpot_level": row.get("level"),
                "reference_count": len(references),
                "reference_lengths": reference_lengths,
                "selected_reference_index": reference_index + 1,
                "selected_reference_method": "annotation_medoid_among_references_with_at_least_four_steps",
                "selected_reference_steps": len(reference),
                "p_gold_source": "official_r4c_human_derivation_and_supporting_facts",
                "canonical_p_gold_count": len(canonical),
                "predicate_eval_eligible": True,
            },
        }
        rank_key = (
            0 if str(row.get("level")) == "hard" else 1,
            -len(canonical),
            -len(reference),
            -int(median(reference_lengths)),
            -min(reference_lengths),
            source_index,
        )
        candidates.append((rank_key, normalized))

    hard_candidates = [item for item in candidates if item[1]["metadata"]["hotpot_level"] == "hard"]
    comparison = sorted(
        (item for item in hard_candidates if item[1]["metadata"]["hotpot_type"] == "comparison"),
        key=lambda item: item[0],
    )
    bridge = sorted(
        (item for item in hard_candidates if item[1]["metadata"]["hotpot_type"] == "bridge"),
        key=lambda item: item[0],
    )
    comparison_quota = min(5, len(comparison), limit)
    selected = comparison[:comparison_quota] + bridge[: limit - comparison_quota]
    if len(selected) != limit:
        raise ValueError(f"Only {len(selected)} valid R4C hard candidates; requested {limit}")
    selected.sort(key=lambda item: item[0])

    rows = []
    for rank, (_, row) in enumerate(selected, start=1):
        row["metadata"]["hard_selection"] = {
            "minimum_median_reference_steps": 4,
            "minimum_canonical_p_gold": 8,
            "required_hotpot_level": "hard",
            "comparison_quota": comparison_quota,
            "ranked_by": "canonical_p_gold_then_selected_reference_steps_then_median_steps_then_minimum_steps",
            "rank": rank,
            "candidate_pool_size": len(hard_candidates),
        }
        rows.append(row)
    write_jsonl(output, rows)
    return len(rows)


def build_two_wiki_evidence_hard(raw_dir: Path, output: Path, limit: int = 100) -> int:
    """Build a diverse 4-hop 2Wiki subset from official evidence annotations."""
    source = raw_dir / "dev.json"
    if not source.exists():
        raise FileNotFoundError(f"Missing official 2Wiki development data: {source}")
    source_rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(source_rows, list):
        raise ValueError(f"2Wiki source must contain a list: {source}")

    candidates = []
    seen_ids: set[str] = set()
    excluded_unresolvable = 0
    for source_index, raw in enumerate(source_rows):
        row_id = str(raw.get("_id") or "").strip()
        if not row_id or row_id in seen_ids:
            raise ValueError(f"Missing or duplicate 2Wiki id: {row_id}")
        seen_ids.add(row_id)
        supports = list(raw.get("supporting_facts") or [])
        evidences = list(raw.get("evidences") or [])
        if raw.get("type") != "bridge_comparison" or len(supports) < 4 or len(evidences) < 4:
            continue
        try:
            source_predicates, reasoning_steps = two_wiki_gold_predicates(raw)
        except ValueError:
            # Some official rows contain out-of-range supporting-fact indices.
            # Exclude them instead of guessing a gold sentence.
            excluded_unresolvable += 1
            continue
        answer = str(raw.get("answer") or "").strip()
        canonical = build_p_gold_from_raw("2wiki_evidence_hard", source_predicates, answer)
        if sum(item["metadata"]["is_final_answer"] for item in canonical) != 1:
            raise ValueError(f"Invalid 2Wiki final predicate: {row_id}")
        context = list(raw.get("context") or [])
        relation_signature = tuple(str(triple[1]).strip().casefold() for triple in evidences)
        normalized = {
            "id": f"2wiki_{row_id}",
            "dataset": "2wiki_evidence_hard",
            "question": format_two_wiki_question(context, str(raw.get("question") or "")),
            "choices": None,
            "gold_answer": answer,
            "gold_reasoning": reasoning_steps,
            "gold_predicates": source_predicates,
            "metadata": {
                "source_dataset": "2wikimultihopqa",
                "source_split": "dev",
                "source_id": row_id,
                "question_type": raw.get("type"),
                "entity_ids": raw.get("entity_ids"),
                "answer_id": raw.get("answer_id"),
                "supporting_fact_count": len(supports),
                "evidence_count": len(evidences),
                "relation_signature": list(relation_signature),
                "context_document_count": len(context),
                "p_gold_source": "official_2wiki_supporting_facts_and_evidence_path",
                "canonical_p_gold_count": len(canonical),
                "predicate_eval_eligible": True,
            },
        }
        context_sentence_count = sum(len(item[1]) for item in context)
        rank_key = (-len(evidences), -len(supports), -len(canonical), -context_sentence_count, source_index)
        candidates.append((rank_key, relation_signature, normalized))
    candidates.sort(key=lambda item: item[0])

    selected = []
    selected_ids: set[str] = set()
    seen_signatures: set[tuple[str, ...]] = set()
    for item in candidates:
        signature = item[1]
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        selected.append(item)
        selected_ids.add(item[2]["id"])
        if len(selected) == limit:
            break
    if len(selected) < limit:
        for item in candidates:
            if item[2]["id"] in selected_ids:
                continue
            selected.append(item)
            selected_ids.add(item[2]["id"])
            if len(selected) == limit:
                break
    if len(selected) != limit:
        raise ValueError(f"Only {len(selected)} valid 2Wiki hard candidates; requested {limit}")

    rows = []
    for rank, (_, _, row) in enumerate(selected, start=1):
        row["metadata"]["hard_selection"] = {
            "required_question_type": "bridge_comparison",
            "minimum_supporting_facts": 4,
            "minimum_evidence_triples": 4,
            "diversified_by_relation_signature": True,
            "excluded_unresolvable_candidate_count": excluded_unresolvable,
            "ranked_by": "evidence_count_then_support_count_then_p_gold_count_then_context_size",
            "rank": rank,
            "candidate_pool_size": len(candidates),
        }
        rows.append(row)
    write_jsonl(output, rows)
    return len(rows)


def _iter_hotpot_rows(raw_dir: Path, wanted_ids: set[str]) -> Iterator[dict[str, Any]]:
    parquet_sources = sorted(raw_dir.glob("hotpot_distractor_*.parquet"))
    if not parquet_sources:
        raise FileNotFoundError(f"No HotpotQA distractor parquet files found in {raw_dir}")
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError("Building R4C requires pyarrow; install requirements.txt") from exc
    columns = ["id", "question", "answer", "type", "level", "supporting_facts", "context"]
    for source in parquet_sources:
        for batch in parquet.ParquetFile(source).iter_batches(columns=columns):
            for row in batch.to_pylist():
                if str(row.get("id")) in wanted_ids:
                    yield row


def _hotpot_context(row: dict[str, Any]) -> list[list[Any]]:
    context = dict(row.get("context") or {})
    titles = list(context.get("title") or [])
    sentence_groups = list(context.get("sentences") or [])
    if len(titles) != len(sentence_groups):
        raise ValueError(f"HotpotQA context length mismatch for {row.get('id')}")
    return [[title, sentences] for title, sentences in zip(titles, sentence_groups)]


def _valid_r4c_references(references: Any) -> bool:
    return isinstance(references, list) and len(references) == 3 and all(isinstance(item, list) for item in references)


def _select_r4c_reference(references: list[list[Any]]) -> int:
    eligible = [index for index, reference in enumerate(references) if len(reference) >= 4]
    if not eligible:
        raise ValueError("R4C hard candidate has no reference with at least four steps")
    signatures = [_r4c_reference_signature(reference) for reference in references]

    def score(index: int) -> tuple[float, int, int]:
        similarity = sum(
            _jaccard(signatures[index], signatures[other])
            for other in range(len(references))
            if other != index
        )
        return similarity, len(references[index]), -index

    return max(eligible, key=score)


def _r4c_reference_signature(reference: list[Any]) -> set[str]:
    text = " ".join(
        " ".join(str(value) for value in step[2])
        for step in reference
        if isinstance(step, list) and len(step) == 3 and isinstance(step[2], list)
    )
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0

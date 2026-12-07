import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.datasets.formatting import (
    cladder_gold_predicates,
    extract_math_boxed_answer,
    format_cladder_question,
    format_math_question,
    math_gold_predicates,
    entailmentbank_gold_predicates,
    entailmentbank_reasoning_steps,
    format_entailmentbank_question,
    format_meqa_question,
    format_multihiertt_question,
    format_musique_question,
    format_pfolio_question,
    format_prontoqa_question,
    format_proofwriter_question,
    multihiertt_gold_predicates,
    musique_gold_predicates,
    parse_multihiertt_program,
    parse_proofwriter_translation,
    prontoqa_reasoning_steps,
    pfolio_gold_predicates,
    meqa_gold_predicates,
    proofwriter_gold_predicates,
    proofwriter_reasoning_steps,
)
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.datasets.reasoning_builders import build_r4c_hard, build_two_wiki_evidence_hard
from src.datasets.fact_verification_builders import (
    build_feverous_hybrid_hard,
    build_hover_4hop_hard,
)
from src.datasets.boardgameqa_builder import build_boardgameqa_depth4_hard
from src.datasets.clutrr_builder import build_clutrr_8to10_hard
from src.datasets.finqa_builder import build_finqa_hard
from src.datasets.break_drop_builder import build_break_drop_hard
from src.utils.io import write_jsonl


def build_entailmentbank(raw_dir: Path, output: Path) -> int:
    rows = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        task, split = _entailmentbank_task_split(path.stem)
        if task != "task2":
            continue
        for raw in _read_jsonl(path):
            rows.append(
                {
                    "id": f"entailmentbank_{path.stem}_{raw.get('id', len(rows))}",
                    "dataset": "entailmentbank",
                    "question": format_entailmentbank_question(raw),
                    "choices": None,
                    "gold_answer": _none_if_empty(raw.get("answer")),
                    "gold_reasoning": entailmentbank_reasoning_steps(raw),
                    "gold_predicates": entailmentbank_gold_predicates(raw),
                    "metadata": {
                        "source_dataset": "entailmentbank",
                        "source_file": str(path.relative_to(output.parents[1])),
                        "task": task,
                        "split": split,
                        "facts": raw.get("meta", {}).get("triples", {}),
                        "hypothesis": raw.get("hypothesis"),
                        "proof": raw.get("proof"),
                        "raw": raw,
                    },
                }
            )
    write_jsonl(output, rows)
    return len(rows)


def build_entailmentbank_hard(
    source: Path,
    output: Path,
    minimum_p_gold_count: int = 8,
) -> int:
    """Preserve the existing hard prefix and append proof-heavy Task 2 rows."""
    source_rows = _read_jsonl(source)
    source_by_id: dict[str, dict[str, Any]] = {}
    source_order: dict[str, int] = {}
    canonical_counts: dict[str, int] = {}
    inference_counts: dict[str, int] = {}
    for position, row in enumerate(source_rows):
        row_id = str(row.get("id") or "")
        if not row_id or row_id in source_by_id:
            continue
        source_by_id[row_id] = row
        source_order[row_id] = position
        canonical = build_p_gold_from_raw(
            "entailmentbank_hard", row.get("gold_predicates") or [], row.get("gold_answer")
        )
        canonical_counts[row_id] = len(canonical)
        inference_counts[row_id] = sum(
            str(predicate.get("type") or "") == "gold_inference" for predicate in canonical
        )

    existing_rows = _read_jsonl(output) if output.exists() else []
    existing_by_id: dict[str, dict[str, Any]] = {}
    prefix_ids = []
    for row in existing_rows:
        row_id = str(row.get("id") or "")
        if row_id in source_by_id and row_id not in existing_by_id:
            existing_by_id[row_id] = row
            prefix_ids.append(row_id)

    eligible_ids = [
        row_id
        for row_id in source_by_id
        if canonical_counts[row_id] >= minimum_p_gold_count
    ]
    appended_ids = sorted(
        (row_id for row_id in eligible_ids if row_id not in existing_by_id),
        key=lambda row_id: (
            -canonical_counts[row_id],
            -inference_counts[row_id],
            source_order[row_id],
        ),
    )
    selected_ids = prefix_ids + appended_ids
    selected = []
    for rank, row_id in enumerate(selected_ids, start=1):
        row = dict(source_by_id[row_id])
        row["dataset"] = "entailmentbank_hard"
        metadata = dict(row.get("metadata") or {})
        previous_selection = dict(
            (existing_by_id.get(row_id, {}).get("metadata") or {}).get("hard_selection") or {}
        )
        metadata["hard_selection"] = {
            "minimum_p_gold_count": minimum_p_gold_count,
            "ranked_by_for_appended_rows": "p_gold_then_inference_count_then_source_order",
            "rank": rank,
            "candidate_pool_size": len(eligible_ids),
            "selection_tier": previous_selection.get("selection_tier")
            or ("preserved_original_prefix" if row_id in existing_by_id else "appended_proof_heavy"),
        }
        row["metadata"] = metadata
        selected.append(row)
    write_jsonl(output, selected)
    return len(selected)


def build_proofwriter(raw_dir: Path, output: Path) -> int:
    """Normalize ProofWriter and retain only official target-proof evidence in P_gold."""
    rows = []
    source_order = 0
    for path in sorted(raw_dir.glob("data-*.jsonl")):
        split = path.stem.replace("data-", "")
        for raw in _read_jsonl(path):
            source_order += 1
            parsed = parse_proofwriter_translation(raw)
            answer = _normalize_proofwriter_answer(parsed["answer"])
            source_predicates = proofwriter_gold_predicates(parsed)
            canonical = build_p_gold_from_raw("proofwriter", source_predicates, answer)
            proof_body = re.split(
                r"\s*;\s*with\s+",
                str(parsed.get("proof") or ""),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            reference_count = sum(
                "answer" not in str(predicate.get("type") or "").lower()
                for predicate in source_predicates
            )
            rule_count = sum(
                "inference" in str(predicate.get("type") or "").lower()
                for predicate in source_predicates
            )
            fact_count = sum(
                "premise" in str(predicate.get("type") or "").lower()
                for predicate in source_predicates
            )
            rows.append(
                {
                    "id": f"proofwriter_{split}_{len(rows) + 1:06d}",
                    "dataset": "proofwriter",
                    "question": format_proofwriter_question(parsed["context"], parsed["question"]),
                    "choices": ["True", "False"],
                    "gold_answer": answer,
                    "gold_reasoning": proofwriter_reasoning_steps(parsed),
                    "gold_predicates": source_predicates,
                    "metadata": {
                        "source_dataset": "proofwriter",
                        "source_file": str(path.relative_to(output.parents[1])),
                        "source_split": split,
                        "source_order": source_order,
                        "facts": _sentences_to_dict(parsed["context"]),
                        "raw": raw,
                        "p_gold_source": "proofwriter_official_proof_and_answer",
                        "official_proof_reference_count": reference_count,
                        "official_proof_fact_count": fact_count,
                        "official_proof_rule_count": rule_count,
                        "official_proof_rule_application_count": proof_body.count("#"),
                        "official_proof_naf_count": len(set(re.findall(r"\bnaf\d+\b", proof_body))),
                        "canonical_p_gold_count": len(canonical),
                        "predicate_eval_eligible": reference_count > 0,
                    },
                }
            )
    write_jsonl(output, rows)
    return len(rows)


def build_proofwriter_hard(source: Path, output: Path, limit: int = 1000) -> int:
    """Select a deterministic proof-intensive subset using official annotations only."""
    rows = _read_jsonl(source)
    candidates = []
    for row in rows:
        metadata = dict(row.get("metadata") or {})
        rule_applications = int(metadata.get("official_proof_rule_application_count") or 0)
        if rule_applications < 4:
            continue
        rank_key = (
            -rule_applications,
            -int(metadata.get("canonical_p_gold_count") or 0),
            -int(metadata.get("official_proof_reference_count") or 0),
            int(metadata.get("source_order") or 0),
        )
        candidates.append((rank_key, row))

    candidates.sort(key=lambda item: item[0])
    if len(candidates) < limit:
        raise ValueError(f"Only {len(candidates)} ProofWriter hard candidates; requested {limit}")

    selected = []
    for rank, (_, source_row) in enumerate(candidates[:limit], start=1):
        row = dict(source_row)
        row["dataset"] = "proofwriter_hard"
        metadata = dict(row.get("metadata") or {})
        metadata["hard_selection"] = {
            "minimum_rule_applications": 4,
            "ranked_by": "rule_applications_then_p_gold_then_unique_proof_references",
            "rank": rank,
            "candidate_pool_size": len(candidates),
        }
        row["metadata"] = metadata
        selected.append(row)
    write_jsonl(output, selected)
    return len(selected)


def build_prontoqa(raw_dir: Path, output: Path) -> int:
    rows = []
    for path in sorted(raw_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for example_id, bundle in sorted(data.items()):
            test = bundle.get("test_example") if isinstance(bundle, dict) else None
            if not isinstance(test, dict):
                continue
            rows.append(
                {
                    "id": f"prontoqa_{path.stem}_{example_id}",
                    "dataset": "prontoqa",
                    "question": format_prontoqa_question(str(test.get("question", "")), str(test.get("query", ""))),
                    "choices": ["True", "False"],
                    "gold_answer": "True" if test.get("chain_of_thought") else "False",
                    "gold_reasoning": prontoqa_reasoning_steps(test),
                    "gold_predicates": [],
                    "metadata": {
                        "source_dataset": "prontoqa",
                        "source_file": str(path.relative_to(output.parents[1])),
                        "split": "all",
                        "query": test.get("query"),
                        "raw": test,
                    },
                }
            )
    write_jsonl(output, rows)
    return len(rows)


def build_meqa(raw_dir: Path, output: Path) -> int:
    """Normalize the official MEQA test split without exposing answer chains in T."""
    source = raw_dir / "collected_test.json"
    if not source.exists():
        raise FileNotFoundError(f"MEQA test split not found: {source}")
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected MEQA list in {source}")

    rows = []
    for raw in data:
        if not isinstance(raw, dict):
            continue
        context = str(raw.get("context") or "").strip()
        question = str(raw.get("question") or "").strip()
        answer = _none_if_empty(raw.get("answer"))
        steps = [str(step).strip() for step in raw.get("explanation") or [] if str(step).strip()]
        if not context or not question or answer is None or not steps:
            continue
        rows.append(
            {
                "id": f"meqa_{raw.get('example_id')}",
                "dataset": "meqa",
                "question": format_meqa_question(context, question),
                "choices": None,
                "gold_answer": answer,
                "gold_reasoning": steps,
                "gold_predicates": meqa_gold_predicates(steps),
                "metadata": {
                    "source_dataset": "meqa",
                    "source_file": str(source.relative_to(output.parents[1])),
                    "split": "official_test",
                    "example_id": raw.get("example_id"),
                    "p_gold_source": "official_meqa_event_chain",
                    "predicate_eval_eligible": True,
                },
            }
        )
    write_jsonl(output, rows)
    return len(rows)


def build_multihiertt(raw_dir: Path, output: Path) -> int:
    """Normalize official MultiHiertt dev examples and verify every gold program."""
    sources = sorted(raw_dir.glob("*.json"))
    if not sources:
        raise FileNotFoundError(f"No official MultiHiertt JSON found in {raw_dir}")

    rows = []
    seen_ids: set[str] = set()
    for source in sources:
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected a list of MultiHiertt examples in {source}")
        for raw in data:
            uid = str(raw.get("uid") or "").strip()
            qa = raw.get("qa") or {}
            question = str(qa.get("question") or "").strip()
            answer = _none_if_empty(qa.get("answer"))
            if not uid or not question or answer is None:
                raise ValueError(f"Incomplete MultiHiertt example in {source}: {uid or '<missing id>'}")
            if uid in seen_ids:
                raise ValueError(f"Duplicate MultiHiertt uid: {uid}")
            seen_ids.add(uid)

            source_predicates, reasoning_steps = multihiertt_gold_predicates(raw)
            program_steps = parse_multihiertt_program(str(qa.get("program") or "").strip())
            if program_steps and not _multihiertt_answer_matches(program_steps[-1]["numeric_value"], answer):
                raise ValueError(f"MultiHiertt program result does not match answer for {uid}")
            canonical = build_p_gold_from_raw("multihiertt", source_predicates, answer)
            if not canonical:
                raise ValueError(f"MultiHiertt example has empty P_gold: {uid}")

            evidence_count = sum(
                1 for predicate in source_predicates if predicate.get("type") == "gold_evidence_premise"
            )
            rows.append(
                {
                    "id": f"multihiertt_dev_{uid}",
                    "dataset": "multihiertt",
                    "question": format_multihiertt_question(
                        list(raw.get("paragraphs") or []),
                        dict(raw.get("table_description") or {}),
                        question,
                    ),
                    "choices": None,
                    "gold_answer": answer,
                    "gold_reasoning": reasoning_steps,
                    "gold_predicates": source_predicates,
                    "metadata": {
                        "source_dataset": "multihiertt",
                        "source_file": str(source.relative_to(output.parents[1])),
                        "split": source.stem,
                        "uid": uid,
                        "question_type": qa.get("question_type"),
                        "p_gold_source": "official_multihiertt_evidence_and_program",
                        "gold_evidence_count": evidence_count,
                        "program_step_count": len(program_steps),
                        "canonical_p_gold_count": len(canonical),
                        "program_answer_validated": bool(program_steps),
                        "predicate_eval_eligible": True,
                    },
                }
            )
    write_jsonl(output, rows)
    return len(rows)


def build_multihiertt_hard(source: Path, output: Path, limit: int = 100) -> int:
    """Select the proof-heaviest valid MultiHiertt rows without model outputs."""
    candidates = []
    for source_index, row in enumerate(_read_jsonl(source)):
        metadata = dict(row.get("metadata") or {})
        evidence_count = int(metadata.get("gold_evidence_count") or 0)
        program_steps = int(metadata.get("program_step_count") or 0)
        if evidence_count < 4 or program_steps < 3:
            continue
        canonical = build_p_gold_from_raw(
            "multihiertt",
            row.get("gold_predicates") or [],
            row.get("gold_answer"),
        )
        candidates.append((len(canonical), program_steps, evidence_count, source_index, row))

    candidates.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    if len(candidates) < limit:
        raise ValueError(f"Only {len(candidates)} valid MultiHiertt hard candidates; requested {limit}")
    selected = []
    for rank, (predicate_count, program_steps, evidence_count, _, row) in enumerate(
        candidates[:limit], start=1
    ):
        hard_row = dict(row)
        hard_row["dataset"] = "multihiertt_hard"
        hard_row["metadata"] = {
            **dict(row.get("metadata") or {}),
            "hard_selection": {
                "ranked_by": "canonical_p_gold_count_desc_then_program_steps_desc_then_evidence_count_desc",
                "minimum_program_steps": 3,
                "minimum_evidence_count": 4,
                "rank": rank,
                "source_pool_size": len(candidates),
                "canonical_p_gold_count": predicate_count,
                "program_step_count": program_steps,
                "gold_evidence_count": evidence_count,
            },
        }
        selected.append(hard_row)
    write_jsonl(output, selected)
    return len(selected)


def build_musique_4hop(raw_dir: Path, output: Path) -> int:
    """Merge official MuSiQue train/dev, retain answerable 4-hop rows, and deduplicate."""
    sources = [
        raw_dir / "musique_ans_v1.0_train.jsonl",
        raw_dir / "musique_ans_v1.0_dev.jsonl",
    ]
    missing = [str(path) for path in sources if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing official MuSiQue files: {', '.join(missing)}")

    rows = []
    seen_ids: set[str] = set()
    for source in sources:
        split = "train" if "_train." in source.name else "dev"
        for raw in _iter_jsonl(source):
            decomposition = raw.get("question_decomposition") or []
            if not raw.get("answerable") or len(decomposition) != 4:
                continue
            uid = str(raw.get("id") or "").strip()
            if not uid:
                raise ValueError(f"MuSiQue row without id in {source}")
            if uid in seen_ids:
                continue
            seen_ids.add(uid)

            final_answer = _none_if_empty(raw.get("answer"))
            if final_answer is None or not _musique_final_answer_matches(raw):
                raise ValueError(f"MuSiQue decomposition does not terminate in the gold answer: {uid}")
            supporting = [item for item in raw.get("paragraphs") or [] if item.get("is_supporting")]
            if len(supporting) != 4:
                raise ValueError(f"MuSiQue 4-hop row must have four supporting paragraphs: {uid}")

            source_predicates, reasoning_steps = musique_gold_predicates(raw)
            canonical = build_p_gold_from_raw("musique_4hop", source_predicates, final_answer)
            if len(canonical) != 8:
                raise ValueError(f"MuSiQue 4-hop row produced {len(canonical)} rather than 8 P_gold units: {uid}")
            rows.append(
                {
                    "id": f"musique_4hop_{uid}",
                    "dataset": "musique_4hop",
                    "question": format_musique_question(list(raw.get("paragraphs") or []), str(raw.get("question") or "")),
                    "choices": None,
                    "gold_answer": final_answer,
                    "gold_reasoning": reasoning_steps,
                    "gold_predicates": source_predicates,
                    "metadata": {
                        "source_dataset": "musique",
                        "source_file": str(source.relative_to(output.parents[1])),
                        "source_split": split,
                        "source_id": uid,
                        "hop_count": 4,
                        "p_gold_source": "official_musique_decomposition_and_supports",
                        "gold_support_count": 4,
                        "gold_inference_count": 4,
                        "canonical_p_gold_count": len(canonical),
                        "final_answer_validated": True,
                        "predicate_eval_eligible": True,
                    },
                }
            )
    write_jsonl(output, rows)
    return len(rows)


def build_cladder_rung3(raw_dir: Path, output: Path) -> int:
    """Normalize official CLadder q-hard Rung-3 rows with validated causal traces."""
    source = raw_dir / "cladder-v1-q-hard.json"
    if not source.exists():
        raise FileNotFoundError(f"CLadder q-hard source not found: {source}")
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of CLadder questions in {source}")

    rows = []
    seen_ids: set[str] = set()
    allowed_query_types = {"ett", "nde", "nie", "det-counterfactual"}
    for source_index, raw in enumerate(data):
        metadata = dict(raw.get("meta") or {})
        if int(metadata.get("rung") or 0) != 3:
            continue
        query_type = str(metadata.get("query_type") or "")
        if query_type not in allowed_query_types:
            raise ValueError(f"Unexpected CLadder Rung-3 query type: {query_type}")
        question_id = str(raw.get("question_id") or "").strip()
        if not question_id or question_id in seen_ids:
            raise ValueError(f"Missing or duplicate CLadder question_id: {question_id}")
        seen_ids.add(question_id)
        given_info = str(raw.get("given_info") or "").strip()
        question = str(raw.get("question") or "").strip()
        answer = str(raw.get("answer") or "").strip().capitalize()
        if not given_info or not question or answer not in {"Yes", "No"}:
            raise ValueError(f"Incomplete CLadder row: {question_id}")

        reasoning = dict(raw.get("reasoning") or {})
        source_predicates, reasoning_steps = cladder_gold_predicates(reasoning)
        _validate_cladder_groundtruth(reasoning["end"], metadata.get("groundtruth"), answer, query_type)
        canonical = build_p_gold_from_raw("cladder_rung3", source_predicates, answer)
        if not canonical or sum(item["metadata"]["is_final_answer"] for item in canonical) != 1:
            raise ValueError(f"Invalid CLadder P_gold: {question_id}")

        rows.append(
            {
                "id": f"cladder_qhard_{question_id}",
                "dataset": "cladder_rung3",
                "question": format_cladder_question(given_info, question),
                "choices": ["Yes", "No"],
                "gold_answer": answer,
                "gold_reasoning": reasoning_steps,
                "gold_predicates": source_predicates,
                "metadata": {
                    "source_dataset": "cladder",
                    "source_file": str(source.relative_to(output.parents[1])),
                    "source_index": source_index,
                    "question_id": question_id,
                    "desc_id": raw.get("desc_id"),
                    "query_type": query_type,
                    "rung": 3,
                    "story_id": metadata.get("story_id"),
                    "graph_id": metadata.get("graph_id"),
                    "model_id": metadata.get("model_id"),
                    "formal_form": metadata.get("formal_form"),
                    "groundtruth": metadata.get("groundtruth"),
                    "p_gold_source": "official_cladder_structured_reasoning",
                    "canonical_p_gold_count": len(canonical),
                    "groundtruth_trace_validated": True,
                    "predicate_eval_eligible": True,
                },
            }
        )
    write_jsonl(output, rows)
    return len(rows)


def build_cladder_rung3_hard(source: Path, output: Path, limit: int = 100) -> int:
    """Select a balanced q-hard Rung-3 subset with one question per causal model."""
    query_order = ["ett", "nde", "nie", "det-counterfactual"]
    if limit % len(query_order):
        raise ValueError("CLadder hard limit must be divisible by four query types")
    quota = limit // len(query_order)
    buckets: dict[str, list[tuple[int, int, int, dict[str, Any]]]] = {
        query_type: [] for query_type in query_order
    }
    for source_index, row in enumerate(_read_jsonl(source)):
        metadata = dict(row.get("metadata") or {})
        query_type = str(metadata.get("query_type") or "")
        if query_type not in buckets:
            continue
        canonical = build_p_gold_from_raw(
            "cladder_rung3",
            row.get("gold_predicates") or [],
            row.get("gold_answer"),
        )
        reasoning_length = sum(len(step) for step in row.get("gold_reasoning") or [])
        buckets[query_type].append((len(canonical), reasoning_length, source_index, row))
    for bucket in buckets.values():
        bucket.sort(key=lambda item: (-item[0], -item[1], item[2]))

    selected: list[tuple[str, int, int, dict[str, Any]]] = []
    used_models: set[str] = set()
    for query_type in query_order:
        count = 0
        for predicate_count, _, _, row in buckets[query_type]:
            model_id = str((row.get("metadata") or {}).get("model_id"))
            if model_id in used_models:
                continue
            used_models.add(model_id)
            selected.append((query_type, predicate_count, count + 1, row))
            count += 1
            if count == quota:
                break
        if count != quota:
            raise ValueError(f"Only {count} unique-model CLadder candidates for {query_type}")

    query_position = {query_type: index for index, query_type in enumerate(query_order)}
    selected.sort(key=lambda item: (item[2], query_position[item[0]]))

    hard_rows = []
    for rank, (query_type, predicate_count, query_rank, row) in enumerate(selected, start=1):
        hard_row = dict(row)
        hard_row["dataset"] = "cladder_rung3_hard"
        hard_row["metadata"] = {
            **dict(row.get("metadata") or {}),
            "hard_selection": {
                "source_variant": "q-hard",
                "rung": 3,
                "balanced_query_types": query_order,
                "per_query_type": quota,
                "one_question_per_model": True,
                "query_type": query_type,
                "query_type_rank": query_rank,
                "rank": rank,
                "canonical_p_gold_count": predicate_count,
            },
        }
        hard_rows.append(hard_row)
    write_jsonl(output, hard_rows)
    return len(hard_rows)


def build_math_level34(raw_dir: Path, output: Path) -> int:
    """Normalize official MATH test rows at Levels 3 and 4."""
    source_rows = list(_iter_math_source_rows(raw_dir))
    if not source_rows:
        raise FileNotFoundError(
            f"No MATH source found in {raw_dir}; expected math_test_level34.jsonl "
            "or the official test/<subject>/*.json tree"
        )

    rows = []
    seen_problems: set[str] = set()
    for source_index, (source, raw) in enumerate(source_rows):
        level_match = re.fullmatch(r"Level\s+([34])", str(raw.get("level") or "").strip())
        if level_match is None:
            continue
        level = int(level_match.group(1))
        problem = str(raw.get("problem") or "").strip()
        solution = str(raw.get("solution") or "").strip()
        subject = str(raw.get("type") or "").strip()
        if not problem or not solution or not subject:
            raise ValueError(f"Incomplete MATH row at source index {source_index}")
        problem_key = re.sub(r"\s+", " ", problem).casefold()
        if problem_key in seen_problems:
            raise ValueError(f"Duplicate MATH problem at source index {source_index}")
        seen_problems.add(problem_key)

        answer = extract_math_boxed_answer(solution)
        source_predicates, reasoning_steps = math_gold_predicates(solution, answer)
        canonical = build_p_gold_from_raw("math_level34", source_predicates, answer)
        if not canonical or sum(item["metadata"]["is_final_answer"] for item in canonical) != 1:
            raise ValueError(f"Invalid MATH P_gold at source index {source_index}")
        digest = hashlib.sha256(f"{problem}\n{solution}".encode("utf-8")).hexdigest()[:16]
        rows.append(
            {
                "id": f"math_test_{digest}",
                "dataset": "math_level34",
                "question": format_math_question(problem),
                "choices": None,
                "gold_answer": answer,
                "gold_reasoning": reasoning_steps,
                "gold_predicates": source_predicates,
                "metadata": {
                    "source_dataset": "math",
                    "source_file": str(source.relative_to(output.parents[1])),
                    "source_index": source_index,
                    "source_row": raw.get("source_row"),
                    "source_category": raw.get("source_category"),
                    "split": "test",
                    "level": level,
                    "subject": subject,
                    "p_gold_source": "official_math_step_by_step_solution",
                    "canonical_p_gold_count": len(canonical),
                    "boxed_answer_validated": True,
                    "predicate_eval_eligible": True,
                },
            }
        )
    if not rows:
        raise ValueError("MATH source contains no valid Level-3/4 examples")
    write_jsonl(output, rows)
    return len(rows)


def _iter_math_source_rows(raw_dir: Path):
    """Yield rows from the local merged file or the official MATH JSON tree."""
    merged = raw_dir / "math_test_level34.jsonl"
    if merged.exists():
        for raw in _read_jsonl(merged):
            yield merged, raw
        return

    for source in sorted((raw_dir / "test").glob("*/*.json")):
        raw = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected a JSON object in MATH source: {source}")
        raw.setdefault("source_category", source.parent.name)
        raw.setdefault("source_row", source.stem)
        yield source, raw


def build_math_level34_hard(source: Path, output: Path, limit: int = 100) -> int:
    """Select a subject/level-balanced subset, prioritizing longer official proofs."""
    buckets: dict[tuple[str, int], list[tuple[int, int, int, dict[str, Any]]]] = {}
    for source_index, row in enumerate(_read_jsonl(source)):
        metadata = dict(row.get("metadata") or {})
        key = (str(metadata.get("subject")), int(metadata.get("level")))
        canonical = build_p_gold_from_raw(
            "math_level34",
            row.get("gold_predicates") or [],
            row.get("gold_answer"),
        )
        solution_length = sum(len(step) for step in row.get("gold_reasoning") or [])
        buckets.setdefault(key, []).append((len(canonical), solution_length, source_index, row))
    for bucket in buckets.values():
        bucket.sort(key=lambda item: (-item[0], -item[1], item[2]))

    ordered_keys = sorted(buckets)
    cursors = {key: 0 for key in ordered_keys}
    selected: list[tuple[tuple[str, int], int, dict[str, Any]]] = []
    while len(selected) < limit:
        made_progress = False
        for key in ordered_keys:
            cursor = cursors[key]
            if cursor >= len(buckets[key]):
                continue
            predicate_count, _, _, row = buckets[key][cursor]
            cursors[key] += 1
            selected.append((key, predicate_count, row))
            made_progress = True
            if len(selected) == limit:
                break
        if not made_progress:
            raise ValueError(f"Only {len(selected)} MATH Level-3/4 hard candidates")

    hard_rows = []
    bucket_ranks: dict[tuple[str, int], int] = {}
    for rank, (key, predicate_count, row) in enumerate(selected, start=1):
        bucket_ranks[key] = bucket_ranks.get(key, 0) + 1
        hard_row = dict(row)
        hard_row["dataset"] = "math_level34_hard"
        hard_row["metadata"] = {
            **dict(row.get("metadata") or {}),
            "hard_selection": {
                "ranked_within_bucket_by": "canonical_p_gold_count_desc_then_solution_length_desc",
                "balanced_by": ["subject", "level"],
                "subject": key[0],
                "level": key[1],
                "bucket_rank": bucket_ranks[key],
                "rank": rank,
                "canonical_p_gold_count": predicate_count,
            },
        }
        hard_rows.append(hard_row)
    write_jsonl(output, hard_rows)
    return len(hard_rows)


def build_pfolio(raw_dir: Path, output: Path) -> int:
    """Align P-FOLIO proofs to public FOLIO tasks without using an LLM."""
    sources = sorted(raw_dir.glob("*.csv"))
    if not sources:
        raise FileNotFoundError(f"No P-FOLIO CSV found in {raw_dir}")
    source = sources[0]
    with source.open(encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))

    official_rows = _load_public_folio_rows(raw_dir)
    official_index: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for official in official_rows:
        key = (_normalize_pfolio_text(official.get("conclusion")), _pfolio_label(official.get("label")) or "")
        official_index.setdefault(key, []).append(official)

    rows = []
    anchors = [index for index, row in enumerate(source_rows) if _pfolio_any_conclusion(row)]
    for anchor_position, start in enumerate(anchors):
        row = source_rows[start]
        conclusion = str(row.get("Conclusions - NL") or "").strip()
        label = _pfolio_label(row.get("Truth Value", ""))
        if not conclusion or label is None:
            continue
        official = _match_public_folio_row(row, label, official_index)
        if official is None:
            continue
        end = anchors[anchor_position + 1] if anchor_position + 1 < len(anchors) else len(source_rows)
        derivations = _pfolio_derivations(source_rows[start + 1 : end])
        premise_list = [str(item).strip() for item in official.get("premises") or [] if str(item).strip()]
        proof_error = _pfolio_proof_error(derivations, len(premise_list))
        if proof_error:
            continue
        conclusion = str(official["conclusion"]).strip()
        label = _pfolio_label(official.get("label"))
        if not premise_list or not conclusion or label is None:
            continue
        premises_text = "\n".join(premise_list)
        gold_predicates = pfolio_gold_predicates(premise_list, derivations)
        story_key = _pfolio_story_key(official)
        official_split = str(official["_official_split"])
        official_row = int(official["_official_row"])
        example_id = official.get("example_id")
        stable_item = str(example_id) if example_id is not None else f"row_{official_row + 1:04d}"
        rows.append(
            {
                "id": f"pfolio_{official_split}_{story_key}_item_{stable_item}",
                "dataset": "pfolio",
                "question": format_pfolio_question(premises_text, conclusion),
                "choices": ["True", "False", "Unknown"],
                "gold_answer": label,
                "gold_reasoning": [step["derivation"] for step in derivations],
                "gold_predicates": gold_predicates,
                "metadata": {
                    "source_dataset": "pfolio",
                    "source_file": str(source.relative_to(output.parents[1])),
                    "official_folio_file": str(official["_official_file"]),
                    "official_split": official_split,
                    "official_row": official_row,
                    "story_id": official.get("story_id"),
                    "story_key": story_key,
                    "example_id": example_id,
                    "truth_value": str(row.get("Truth Value") or "").strip(),
                    "premises": premise_list,
                    "conclusion": conclusion,
                    "derivations": derivations,
                    "p_gold_source": "official_pfolio_human_proof",
                    "task_alignment": "unique_public_folio_claim_and_label",
                    "proof_validation": "references_resolved",
                    "predicate_eval_eligible": label != "Unknown" and bool(gold_predicates),
                },
            }
        )
    write_jsonl(output, rows)
    return len(rows)


def build_pfolio_hard(source: Path, output: Path, limit: int = 100) -> int:
    """Select proof-heavy rows while allowing at most one claim per story."""
    best_by_story: dict[str, tuple[int, int, int, dict[str, Any]]] = {}
    for source_index, row in enumerate(_read_jsonl(source)):
        metadata = dict(row.get("metadata") or {})
        if not metadata.get("predicate_eval_eligible") or metadata.get("proof_validation") != "references_resolved":
            continue
        canonical = build_p_gold_from_raw(
            "pfolio",
            row.get("gold_predicates") or [],
            row.get("gold_answer"),
        )
        if not canonical:
            continue
        proof_steps = len(row.get("gold_reasoning") or [])
        story_key = str(metadata.get("story_key") or row.get("id"))
        candidate = (len(canonical), proof_steps, source_index, row)
        incumbent = best_by_story.get(story_key)
        if incumbent is None or candidate[:2] > incumbent[:2]:
            best_by_story[story_key] = candidate

    ranked = list(best_by_story.values())
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    selected = []
    for rank, (predicate_count, proof_steps, _, row) in enumerate(ranked[:limit], start=1):
        hard_row = dict(row)
        hard_row["dataset"] = "pfolio_hard"
        hard_row["metadata"] = {
            **dict(row.get("metadata") or {}),
            "hard_selection": {
                "ranked_by": "one_per_story_then_canonical_p_gold_count_desc_then_proof_steps_desc",
                "one_per_story": True,
                "rank": rank,
                "source_pool_size": len(ranked),
                "canonical_p_gold_count": predicate_count,
                "gold_proof_steps": proof_steps,
            },
        }
        selected.append(hard_row)
    write_jsonl(output, selected)
    return len(selected)


def _load_public_folio_rows(raw_dir: Path) -> list[dict[str, Any]]:
    paths = sorted(raw_dir.glob("folio-*.jsonl"))
    if not paths:
        raise FileNotFoundError(
            f"Public FOLIO JSONL files are required to validate P-FOLIO task alignment in {raw_dir}"
        )
    rows: list[dict[str, Any]] = []
    for path in paths:
        split = path.stem.removeprefix("folio-")
        for row_number, row in enumerate(_read_jsonl(path)):
            item = dict(row)
            item["_official_split"] = split
            item["_official_row"] = row_number
            item["_official_file"] = str(path)
            rows.append(item)
    return rows


def _match_public_folio_row(
    proof_row: dict[str, str],
    label: str,
    official_index: dict[tuple[str, str], list[dict[str, Any]]],
) -> dict[str, Any] | None:
    conclusion = str(proof_row.get("Conclusions - NL") or "").strip()
    candidates = official_index.get((_normalize_pfolio_text(conclusion), label), [])
    source_story_id = str(proof_row.get("story_id") or "").strip()
    if source_story_id:
        same_story = [item for item in candidates if str(item.get("story_id") or "").strip() == source_story_id]
        if len(same_story) == 1:
            return same_story[0]
    return candidates[0] if len(candidates) == 1 else None


def _normalize_pfolio_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _pfolio_story_key(row: dict[str, Any]) -> str:
    story_id = row.get("story_id")
    if story_id is not None and str(story_id).strip():
        return f"story_{story_id}"
    premises = "\n".join(str(item) for item in row.get("premises") or [])
    digest = hashlib.sha256(_normalize_pfolio_text(premises).encode("utf-8")).hexdigest()[:12]
    return f"premises_{digest}"


def _pfolio_any_conclusion(row: dict[str, str]) -> str:
    return str(row.get("Conclusions - NL") or row.get("Corrected Conclusions - NL") or "").strip()


def _pfolio_label(value: Any) -> str | None:
    normalized = str(value or "").strip().upper()
    return {"T": "True", "TRUE": "True", "F": "False", "FALSE": "False", "U": "Unknown", "UNKNOWN": "Unknown"}.get(normalized)


def _pfolio_proof_error(derivations: list[dict[str, Any]], premise_count: int) -> str | None:
    if not derivations:
        return "empty_proof"
    seen: set[str] = set()
    for step in derivations:
        step_id = str(step.get("id") or "").upper()
        if not re.fullmatch(r"D\d+", step_id) or step_id in seen:
            return "invalid_or_duplicate_step_id"
        for raw_reference in step.get("premises_used") or []:
            reference = str(raw_reference).strip().upper()
            if re.fullmatch(r"D\d+", reference):
                if reference not in seen:
                    return "unresolved_or_forward_derivation_reference"
                continue
            premise_match = re.fullmatch(r"P?(\d+)", reference)
            if premise_match is None or not 1 <= int(premise_match.group(1)) <= premise_count:
                return "invalid_premise_reference"
        seen.add(step_id)
    return None


def _pfolio_derivations(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    derivations: list[dict[str, Any]] = []
    for row in rows:
        text = str(row.get("Derivation - Corrected") or row.get("Derivation") or "").strip()
        if not text:
            continue
        step_id = str(row.get("Derivation \nindex") or "").strip().upper()
        references = [
            part.strip()
            for part in re.split(r"[,;，、]", str(row.get("Premises \nused") or ""))
            if part.strip()
        ]
        derivations.append(
            {
                "id": step_id,
                "premises_used": references,
                "derivation": text,
                "inference_rule": str(row.get("Inference rule") or "").strip(),
            }
        )
    return derivations


def _validate_cladder_groundtruth(
    final_trace: Any,
    groundtruth: Any,
    answer: str,
    query_type: str,
) -> None:
    trace = str(final_trace).strip()
    if query_type == "det-counterfactual":
        if trace not in {"0", "1"} or int(trace) != int(groundtruth):
            raise ValueError(f"CLadder deterministic trace disagrees with groundtruth: {trace}, {groundtruth}")
        if (trace == "1") != (answer == "Yes"):
            raise ValueError(f"CLadder deterministic trace disagrees with answer: {trace}, {answer}")
        return
    match = re.fullmatch(
        r"([-+]?\d+(?:\.\d+)?)\s*(?:<=|>=|<|>|=)\s*[-+]?\d+(?:\.\d+)?",
        trace,
    )
    if match is None:
        raise ValueError(f"Unsupported CLadder final trace: {trace}")
    rounded_value = float(match.group(1))
    if not math.isclose(rounded_value, float(groundtruth), rel_tol=0.02, abs_tol=0.011):
        raise ValueError(f"CLadder final trace disagrees with groundtruth: {trace}, {groundtruth}")


def _multihiertt_answer_matches(program_value: float, gold_answer: str) -> bool:
    try:
        normalized = str(gold_answer).strip().replace(",", "")
        gold_value = float(normalized[:-1] if normalized.endswith("%") else normalized)
    except ValueError:
        return False
    return math.isclose(program_value, gold_value, rel_tol=1e-4, abs_tol=1e-4) or math.isclose(
        program_value * 100.0,
        gold_value,
        rel_tol=1e-4,
        abs_tol=1e-4,
    )


def _musique_final_answer_matches(row: dict[str, Any]) -> bool:
    decomposition = row.get("question_decomposition") or []
    if not decomposition:
        return False
    final_step_answer = _normalize_answer_text(decomposition[-1].get("answer"))
    accepted = {_normalize_answer_text(row.get("answer"))}
    accepted.update(_normalize_answer_text(value) for value in row.get("answer_aliases") or [])
    return bool(final_step_answer) and final_step_answer in accepted


def _normalize_answer_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _entailmentbank_task_split(stem: str) -> tuple[str, str]:
    parts = stem.split("_")
    if len(parts) >= 2:
        return parts[0], parts[1]
    return stem, "unknown"


def _sentences_to_dict(context: str) -> dict[str, str]:
    matches = list(__import__("re").finditer(r"(sent\d+):\s*", context))
    facts: dict[str, str] = {}
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(context)
        facts[match.group(1)] = context[start:end].strip()
    return facts


def _normalize_proofwriter_answer(answer: str) -> str | None:
    value = answer.strip()
    if not value:
        return None
    lowered = value.lower()
    if lowered in {"true", "false", "unknown"}:
        return lowered.capitalize()
    return value


def _none_if_empty(value: Any) -> str | None:
    value = "" if value is None else str(value).strip()
    return value or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build normalized dataset JSONL files with explicit prompt-side formatting.")
    parser.add_argument(
        "--dataset",
        choices=[
            "all",
            "entailmentbank",
            "entailmentbank_hard",
            "proofwriter",
            "proofwriter_hard",
            "prontoqa",
            "pfolio",
            "pfolio_hard",
            "meqa",
            "multihiertt",
            "multihiertt_hard",
            "musique_4hop",
            "cladder_rung3",
            "cladder_rung3_hard",
            "math_level34",
            "math_level34_hard",
            "r4c_hard",
            "2wiki_evidence_hard",
            "boardgameqa_depth4_hard",
            "clutrr_8to10_hard",
            "finqa_hard",
            "break_drop_hard",
            "hover_4hop_hard",
            "feverous_hybrid_hard",
        ],
        default="all",
    )
    args = parser.parse_args()

    counts = {}
    if args.dataset in {"all", "entailmentbank", "entailmentbank_hard"}:
        source = Path("data/raw/entailmentbank.jsonl")
        if args.dataset != "entailmentbank_hard" or not source.exists():
            counts["entailmentbank"] = build_entailmentbank(
                Path("data/raw/entailmentbank_source"), source
            )
        if args.dataset in {"all", "entailmentbank_hard"}:
            counts["entailmentbank_hard"] = build_entailmentbank_hard(
                source, Path("data/raw/entailmentbank_hard.jsonl")
            )
    if args.dataset in {"all", "proofwriter", "proofwriter_hard"}:
        source = Path("data/raw/proofwriter.jsonl")
        if args.dataset != "proofwriter_hard" or not source.exists():
            counts["proofwriter"] = build_proofwriter(Path("data/raw/proofwriter_source"), source)
        if args.dataset in {"all", "proofwriter_hard"}:
            counts["proofwriter_hard"] = build_proofwriter_hard(
                source, Path("data/raw/proofwriter_hard.jsonl")
            )
    if args.dataset in {"all", "prontoqa"}:
        counts["prontoqa"] = build_prontoqa(Path("data/raw/prontoqa_source"), Path("data/raw/prontoqa.jsonl"))
    if args.dataset in {"all", "pfolio"}:
        counts["pfolio"] = build_pfolio(Path("data/raw/pfolio_source"), Path("data/raw/pfolio.jsonl"))
    if args.dataset in {"all", "pfolio_hard"}:
        source = Path("data/raw/pfolio.jsonl")
        if args.dataset == "pfolio_hard" or not source.exists():
            build_pfolio(Path("data/raw/pfolio_source"), source)
        counts["pfolio_hard"] = build_pfolio_hard(source, Path("data/raw/pfolio_hard.jsonl"))
    if args.dataset in {"all", "meqa"}:
        counts["meqa"] = build_meqa(Path("data/raw/meqa_source"), Path("data/raw/meqa.jsonl"))
    if args.dataset in {"all", "multihiertt", "multihiertt_hard"}:
        source = Path("data/raw/multihiertt.jsonl")
        if args.dataset != "multihiertt_hard" or not source.exists():
            counts["multihiertt"] = build_multihiertt(
                Path("data/raw/multihiertt_source"), source
            )
        if args.dataset in {"all", "multihiertt_hard"}:
            counts["multihiertt_hard"] = build_multihiertt_hard(
                source, Path("data/raw/multihiertt_hard.jsonl")
            )
    if args.dataset in {"all", "musique_4hop"}:
        counts["musique_4hop"] = build_musique_4hop(
            Path("data/raw/musique_source"), Path("data/raw/musique_4hop.jsonl")
        )
    if args.dataset in {"all", "cladder_rung3", "cladder_rung3_hard"}:
        source = Path("data/raw/cladder_rung3.jsonl")
        if args.dataset != "cladder_rung3_hard" or not source.exists():
            counts["cladder_rung3"] = build_cladder_rung3(
                Path("data/raw/cladder_source"), source
            )
        if args.dataset in {"all", "cladder_rung3_hard"}:
            counts["cladder_rung3_hard"] = build_cladder_rung3_hard(
                source, Path("data/raw/cladder_rung3_hard.jsonl")
            )
    if args.dataset in {"all", "math_level34", "math_level34_hard"}:
        source = Path("data/raw/math_level34.jsonl")
        if args.dataset != "math_level34_hard" or not source.exists():
            counts["math_level34"] = build_math_level34(
                Path("data/raw/math_source"), source
            )
        if args.dataset in {"all", "math_level34_hard"}:
            counts["math_level34_hard"] = build_math_level34_hard(
                source, Path("data/raw/math_level34_hard.jsonl")
            )
    if args.dataset in {"all", "r4c_hard"}:
        counts["r4c_hard"] = build_r4c_hard(
            Path("data/raw/r4c_source"), Path("data/raw/r4c_hard.jsonl")
        )
    if args.dataset in {"all", "2wiki_evidence_hard"}:
        counts["2wiki_evidence_hard"] = build_two_wiki_evidence_hard(
            Path("data/raw/2wiki_source"), Path("data/raw/2wiki_evidence_hard.jsonl")
        )
    if args.dataset in {"all", "boardgameqa_depth4_hard"}:
        counts["boardgameqa_depth4_hard"] = build_boardgameqa_depth4_hard(
            Path("data/raw/boardgameqa_source/BoardgameQA-Main-depth4"),
            Path("data/raw/boardgameqa_depth4_hard.jsonl"),
        )

    if args.dataset in {"all", "clutrr_8to10_hard"}:
        counts["clutrr_8to10_hard"] = build_clutrr_8to10_hard(
            Path("data/raw/clutrr_source"), Path("data/raw/clutrr_8to10_hard.jsonl")
        )
    if args.dataset in {"all", "finqa_hard"}:
        counts["finqa_hard"] = build_finqa_hard(
            Path("data/raw/finqa_source"), Path("data/raw/finqa_hard.jsonl")
        )
    if args.dataset in {"all", "break_drop_hard"}:
        counts["break_drop_hard"] = build_break_drop_hard(
            Path("data/raw/break_drop_source"), Path("data/raw/break_drop_hard.jsonl")
        )
    if args.dataset in {"all", "hover_4hop_hard"}:
        counts["hover_4hop_hard"] = build_hover_4hop_hard(
            Path("data/raw/hover_source"), Path("data/raw/hover_4hop_hard.jsonl")
        )
    if args.dataset in {"all", "feverous_hybrid_hard"}:
        counts["feverous_hybrid_hard"] = build_feverous_hybrid_hard(
            Path("data/raw/feverous_source"), Path("data/raw/feverous_hybrid_hard.jsonl")
        )

    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

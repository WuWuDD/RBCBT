import hashlib
import json
import re
from pathlib import Path
from typing import Any

from src.datasets.formatting import boardgameqa_query, format_boardgameqa_question
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.utils.io import write_jsonl


_SUMMARY_RE = re.compile(
    r'So the statement "([^"]+)" is (proved|disproved) and the answer is "(yes|no)"\.',
    re.IGNORECASE,
)
_TYPE1_RE = re.compile(
    r'(Rule\d+) has a higher preference than the conflicting rules \(([^)]+)\)',
    re.IGNORECASE,
)
_TYPE2_RE = re.compile(
    r'for the conflicting and higher priority rule (Rule\d+) we cannot prove the antecedent "([^"]+)"',
    re.IGNORECASE,
)


def parse_boardgameqa_proof(proof: str) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Parse the official natural-language proof without using an LLM."""
    summary_match = _SUMMARY_RE.search(proof)
    if not summary_match:
        raise ValueError("BoardgameQA proof has no valid final summary")
    summary = {
        "statement": summary_match.group(1).strip(),
        "label": summary_match.group(2).lower(),
        "answer": summary_match.group(3).lower(),
        "text": summary_match.group(0).strip(),
    }

    steps = []
    chunks = [
        chunk.strip()
        for chunk in re.split(r"(?=We know )", proof)
        if chunk.strip().startswith("We know ")
    ]
    for source_index, chunk in enumerate(chunks, start=1):
        known_match = re.match(r"We know (.*?), and according to (Rule\d+) ", chunk, re.DOTALL)
        rule_text_match = re.search(r'according to Rule\d+ "([^"]+)"', chunk, re.DOTALL)
        conclusion_match = re.search(r'so we can conclude "([^"]+)"\.', chunk, re.DOTALL)
        if not (known_match and rule_text_match and conclusion_match):
            raise ValueError(f"Cannot parse BoardgameQA proof step {source_index}: {chunk[:160]}")
        type1_match = _TYPE1_RE.search(chunk)
        type2_match = _TYPE2_RE.search(chunk)
        conflict = None
        if type1_match:
            conflict = {
                "type": "type1",
                "applied_rule": type1_match.group(1),
                "conflicting_rules": [
                    value.strip() for value in type1_match.group(2).split(",") if value.strip()
                ],
            }
        elif type2_match:
            conflict = {
                "type": "type2",
                "applied_rule": known_match.group(2),
                "higher_priority_rule": type2_match.group(1),
                "unproved_antecedent": type2_match.group(2).strip(),
            }
        steps.append(
            {
                "source_index": source_index,
                "known": known_match.group(1).strip(),
                "rule_id": known_match.group(2),
                "rule_text": rule_text_match.group(1).strip(),
                "conclusion": conclusion_match.group(1).strip(),
                "conflict": conflict,
                "text": chunk[: conclusion_match.end()].strip(),
            }
        )
    if not steps:
        raise ValueError("BoardgameQA proof contains no inference steps")
    return steps, summary


def target_relevant_boardgameqa_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backtrace the last official inference and discard unrelated proof branches."""
    selected = {len(steps) - 1}
    agenda = [len(steps) - 1]
    while agenda:
        child_index = agenda.pop()
        known = _normalize(steps[child_index]["known"])
        for parent_index in range(child_index):
            conclusion = _normalize(steps[parent_index]["conclusion"])
            if conclusion and conclusion in known and parent_index not in selected:
                selected.add(parent_index)
                agenda.append(parent_index)

    relevant = []
    for index in sorted(selected):
        step = dict(steps[index])
        step["parent_source_indices"] = [
            parent_index + 1
            for parent_index in sorted(selected)
            if parent_index < index
            and _normalize(steps[parent_index]["conclusion"]) in _normalize(step["known"])
        ]
        relevant.append(step)
    return relevant


def boardgameqa_gold_predicates(
    relevant_steps: list[dict[str, Any]],
    summary: dict[str, str],
) -> list[dict[str, Any]]:
    """Build atomic P_gold units exclusively from the target-relevant proof chain."""
    predicates = []
    chain_source_indices = {step["source_index"] for step in relevant_steps}
    sequence = 0
    for step in relevant_steps:
        parent_conclusions = [
            parent["conclusion"]
            for parent in relevant_steps
            if parent["source_index"] in step["parent_source_indices"]
        ]
        residual = _remove_derived_support(step["known"], parent_conclusions)
        if residual:
            sequence += 1
            predicates.append(
                {
                    "type": "gold_proof_premise",
                    "content": residual,
                    "metadata": {
                        "step_index": sequence,
                        "source_proof_step": step["source_index"],
                        "source_text": residual,
                        "derived_from": "official_boardgameqa_target_relevant_proof",
                    },
                }
            )

        conflict = step.get("conflict")
        if conflict:
            sequence += 1
            if conflict["type"] == "type1":
                competing = ", ".join(conflict["conflicting_rules"])
                content = (
                    f'{conflict["applied_rule"]} has higher preference than the conflicting '
                    f'rule(s) {competing}.'
                )
            else:
                content = (
                    f'The higher-priority conflicting {conflict["higher_priority_rule"]} is inapplicable '
                    f'because its antecedent "{conflict["unproved_antecedent"]}" cannot be proved, '
                    f'so {conflict["applied_rule"]} remains applicable.'
                )
            predicates.append(
                {
                    "type": "gold_preference_inference",
                    "content": content,
                    "metadata": {
                        "step_index": sequence,
                        "source_proof_step": step["source_index"],
                        "conflict": conflict,
                        "source_text": step["text"],
                        "derived_from": "official_boardgameqa_target_relevant_proof",
                    },
                }
            )

        sequence += 1
        predicates.append(
            {
                "type": "gold_proof_inference",
                "content": step["conclusion"],
                "metadata": {
                    "step_index": sequence,
                    "source_proof_step": step["source_index"],
                    "rule_id": step["rule_id"],
                    "rule_text": step["rule_text"],
                    "conclusion_text": step["conclusion"],
                    "parent_source_indices": step["parent_source_indices"],
                    "source_text": step["text"],
                    "derived_from": "official_boardgameqa_target_relevant_proof",
                },
            }
        )

    if not chain_source_indices:
        raise ValueError("Cannot construct BoardgameQA P_gold from an empty target chain")
    sequence += 1
    predicates.append(
        {
            "type": "gold_answer_inference",
            "content": f'{summary["label"]}: {summary["statement"]}; answer: {summary["answer"]}',
            "metadata": {
                "step_index": sequence,
                "answer": summary["answer"],
                "label": summary["label"],
                "statement": summary["statement"],
                "source_text": summary["text"],
                "derived_from": "official_boardgameqa_target_relevant_proof",
            },
        }
    )
    return predicates


def build_boardgameqa_depth4_hard(raw_dir: Path, output: Path, limit: int = 100) -> int:
    """Build a balanced hard subset from official BoardgameQA depth-4 data."""
    candidates: dict[str, list[tuple[tuple[Any, ...], dict[str, Any]]]] = {
        "proved": [],
        "disproved": [],
    }
    seen_ids = set()
    source_order = 0
    for split in ("train", "valid", "test"):
        source = raw_dir / f"{split}.json"
        if not source.exists():
            raise FileNotFoundError(f"Missing official BoardgameQA depth-4 split: {source}")
        rows = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"BoardgameQA split must contain a JSON list: {source}")
        for source_index, raw in enumerate(rows):
            source_order += 1
            label = str(raw.get("label") or "").strip().lower()
            if label not in candidates:
                continue
            steps, summary = parse_boardgameqa_proof(str(raw.get("proof") or ""))
            if summary["label"] != label:
                raise ValueError(f"BoardgameQA label/proof mismatch in {split}[{source_index}]")
            expected_answer = "yes" if label == "proved" else "no"
            if summary["answer"] != expected_answer:
                raise ValueError(f"BoardgameQA answer/proof mismatch in {split}[{source_index}]")
            relevant = target_relevant_boardgameqa_steps(steps)
            type1_count = sum((step.get("conflict") or {}).get("type") == "type1" for step in relevant)
            type2_count = sum((step.get("conflict") or {}).get("type") == "type2" for step in relevant)
            if type2_count == 0:
                continue

            source_predicates = boardgameqa_gold_predicates(relevant, summary)
            canonical = build_p_gold_from_raw("boardgameqa_depth4_hard", source_predicates, expected_answer)
            if len(canonical) < 8:
                continue
            if sum(item["metadata"]["is_final_answer"] for item in canonical) != 1:
                raise ValueError(f"Invalid BoardgameQA final predicate in {split}[{source_index}]")

            source_key = f'{raw.get("theory", "")}\n{raw.get("goal", "")}'
            source_id = hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:16]
            if source_id in seen_ids:
                raise ValueError(f"Duplicate BoardgameQA instance: {source_id}")
            seen_ids.add(source_id)
            question = boardgameqa_query(str(raw.get("example") or ""))
            normalized = {
                "id": f"boardgameqa_depth4_{source_id}",
                "dataset": "boardgameqa_depth4_hard",
                "question": format_boardgameqa_question(
                    str(raw.get("facts") or ""),
                    str(raw.get("rules") or ""),
                    str(raw.get("preferences") or ""),
                    question,
                ),
                "choices": None,
                "gold_answer": expected_answer,
                "gold_reasoning": [step["text"] for step in relevant] + [summary["text"]],
                "gold_predicates": source_predicates,
                "metadata": {
                    "source_dataset": "boardgameqa",
                    "source_split": split,
                    "source_index": source_index,
                    "source_id": source_id,
                    "depth": 4,
                    "label": label,
                    "goal": raw.get("goal"),
                    "target_chain_step_count": len(relevant),
                    "target_type1_conflict_count": type1_count,
                    "target_type2_conflict_count": type2_count,
                    "target_conflict_count": type1_count + type2_count,
                    "official_total_proof_step_count": len(steps),
                    "fact_count": _sentence_count(str(raw.get("facts") or "")),
                    "rule_count": len(re.findall(r"\bRule\d+:", str(raw.get("rules") or ""))),
                    "preference_count": len(
                        re.findall(r"\bRule\d+ is preferred over Rule\d+", str(raw.get("preferences") or ""))
                    ),
                    "p_gold_source": "official_boardgameqa_target_relevant_proof",
                    "canonical_p_gold_count": len(canonical),
                    "predicate_eval_eligible": True,
                },
            }
            rank_key = (
                -type2_count,
                -(type1_count + type2_count),
                -len(relevant),
                -len(canonical),
                -normalized["metadata"]["rule_count"],
                source_order,
            )
            candidates[label].append((rank_key, normalized))

    proved_quota = (limit + 1) // 2
    disproved_quota = limit // 2
    selected_by_label = {}
    for label, quota in (("proved", proved_quota), ("disproved", disproved_quota)):
        ranked = sorted(candidates[label], key=lambda item: item[0])
        if len(ranked) < quota:
            raise ValueError(f"Only {len(ranked)} valid BoardgameQA {label} candidates; requested {quota}")
        selected_by_label[label] = ranked[:quota]

    rows = []
    while selected_by_label["proved"] or selected_by_label["disproved"]:
        for label in ("proved", "disproved"):
            if selected_by_label[label]:
                _, row = selected_by_label[label].pop(0)
                rows.append(row)
    pool_size = sum(len(values) for values in candidates.values())
    for rank, row in enumerate(rows, start=1):
        row["metadata"]["hard_selection"] = {
            "required_depth": 4,
            "allowed_labels": ["proved", "disproved"],
            "excluded_label": "unknown",
            "required_target_type2_conflict": True,
            "minimum_target_chain_steps": 4,
            "minimum_canonical_p_gold": 8,
            "label_balance": {"proved": proved_quota, "disproved": disproved_quota},
            "ranked_by": "type2_conflicts_then_all_conflicts_then_target_chain_then_p_gold_then_rules",
            "rank": rank,
            "candidate_pool_size": pool_size,
        }
    write_jsonl(output, rows)
    return len(rows)


def _remove_derived_support(known: str, parent_conclusions: list[str]) -> str:
    residual = known
    for conclusion in sorted(parent_conclusions, key=len, reverse=True):
        residual = re.sub(re.escape(conclusion), " ", residual, flags=re.IGNORECASE)
    residual = re.sub(r"^[\s,;]*(?:and|both)\b", "", residual, flags=re.IGNORECASE)
    residual = re.sub(r"\b(?:and|both)[\s,;]*$", "", residual, flags=re.IGNORECASE)
    residual = re.sub(r"\s*[,;]\s*", ", ", residual)
    residual = re.sub(r"\s+", " ", residual).strip(" ,;")
    return residual if _normalize(residual) not in {"", "and", "both"} else ""


def _sentence_count(text: str) -> int:
    return len([part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()])


def _normalize(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()

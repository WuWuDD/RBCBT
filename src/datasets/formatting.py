import re
from typing import Any


# Centralized dataset-to-task formatting.
# Edit these functions/templates when you want to change what the LLM sees as T.
# Keep gold answers, proofs, and chains out of the question string unless they are
# genuinely part of the test-time task input.


def format_entailmentbank_question(row: dict[str, Any]) -> str:
    """EntailmentBank task input.

    Uses context and question only. The original answer and proof/hypothesis are
    evaluation annotations and must not be included in the prompt-side question.
    """
    context = _clean(row.get("context", ""))
    question = _clean(row.get("question") or row.get("meta", {}).get("question_text", ""))
    return _join_sections(
        ("Context", context),
        ("Question", question),
    )


def format_proofwriter_question(context: str, statement: str) -> str:
    """ProofWriter task input.

    Uses facts/rules and the queried statement only. The answer/proof fields are
    kept as gold annotations and are not included in the question string.
    """
    return _join_sections(
        ("Context", _clean(context)),
        ("Statement", _clean(statement)),
        ("Task", "Determine whether the statement is True or False."),
    )


def format_prontoqa_question(facts: str, query: str) -> str:
    """PrOntoQA task input.

    Uses the test example facts and proof goal only. In-context examples and
    chain_of_thought are annotations and must not be included.
    """
    return _join_sections(
        ("Context", _clean(facts)),
        ("Claim", _clean(_strip_prove_prefix(query))),
        ("Task", "Determine whether the claim follows from the context."),
    )


def format_meqa_question(context: str, question: str) -> str:
    """MEQA task input using only the news context and event question."""
    return _join_sections(
        ("Context", _clean(context)),
        ("Question", _clean(question)),
        ("Task", "Answer the question using only the information in the context."),
    )


def format_pfolio_question(premises: str, conclusion: str) -> str:
    """P-FOLIO task input without the human proof annotation."""
    return _join_sections(
        ("Premises", _clean(premises)),
        ("Claim", _clean(conclusion)),
        ("Task", "Determine whether the claim is True, False, or Unknown from the premises."),
    )


def parse_proofwriter_translation(row: dict[str, Any]) -> dict[str, str]:
    translation = row.get("translation", {})
    en = str(translation.get("en", ""))
    ro = str(translation.get("ro", ""))
    return {
        "context": _extract_marker(en, "$context$"),
        "question": _extract_marker(en, "$question$"),
        "answer": _extract_marker(ro, "$answer$"),
        "proof": _extract_marker(ro, "$proof$"),
    }


def entailmentbank_reasoning_steps(row: dict[str, Any]) -> list[str]:
    proof_text = _clean(row.get("full_text_proof", ""))
    if not proof_text:
        proof = _clean(row.get("proof", ""))
        return [proof] if proof else []
    markers = re.split(r"(?=\[(?:BECAUSE|INFER)\])", proof_text)
    return [_clean(part) for part in markers if _clean(part)]


def entailmentbank_gold_predicates(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministically split EntailmentBank full_text_proof into P_gold.

    The parser does not call an LLM. It reads annotations of the form:
    [BECAUSE] premise [AND] premise [INFER] int1: conclusion ...
    and emits explicit premise/inference predicates with source text metadata.
    """
    proof_text = _clean(row.get("full_text_proof", ""))
    predicates: list[dict[str, Any]] = []
    if not proof_text:
        return predicates

    tokens = re.split(r"\s*\[(BECAUSE|AND|INFER)\]\s*", proof_text)
    current_premises: list[str] = []
    step_index = 1
    premise_index = 1
    for i in range(1, len(tokens), 2):
        marker = tokens[i]
        text = _clean(tokens[i + 1] if i + 1 < len(tokens) else "")
        if not text:
            continue
        if marker in {"BECAUSE", "AND"}:
            current_premises.append(text)
            predicates.append(
                {
                    "type": "gold_proof_premise",
                    "content": f"gold_premise(step={step_index}, premise={premise_index}, text={text!r})",
                    "metadata": {
                        "derived_from": "entailmentbank_full_text_proof",
                        "marker": marker,
                        "step_index": step_index,
                        "premise_index": premise_index,
                        "source_text": text,
                    },
                }
            )
            premise_index += 1
        elif marker == "INFER":
            conclusion_id, conclusion_text = _split_inference_text(text)
            predicates.append(
                {
                    "type": "gold_proof_inference",
                    "content": f"gold_infer(step={step_index}, conclusion={conclusion_text!r})",
                    "metadata": {
                        "derived_from": "entailmentbank_full_text_proof",
                        "marker": marker,
                        "step_index": step_index,
                        "conclusion_id": conclusion_id,
                        "source_text": text,
                        "conclusion_text": conclusion_text,
                        "premises": list(current_premises),
                    },
                }
            )
            current_premises = []
            step_index += 1
            premise_index = 1

    return predicates


def proofwriter_reasoning_steps(parsed: dict[str, str]) -> list[str]:
    proof = _clean(parsed.get("proof", ""))
    if not proof or proof.lower() in {"none", "unknown"}:
        return []
    return [step.strip() for step in re.split(r"\s*[;&]\s*", proof) if step.strip()]


def prontoqa_reasoning_steps(example: dict[str, Any]) -> list[str]:
    chain = example.get("chain_of_thought") or []
    return [_clean(step) for step in chain if _clean(step)]


def meqa_gold_predicates(steps: list[str]) -> list[dict[str, Any]]:
    """Mechanically convert MEQA's annotated event chain into P_gold."""
    predicates: list[dict[str, Any]] = []
    conclusions: dict[int, str] = {}
    for step_index, raw_step in enumerate(steps, start=1):
        query, conclusion, context_offset = _split_meqa_step(raw_step)
        parent_indices = [int(value) for value in re.findall(r"#(\d+)", query)]
        parent_texts: list[str] = []
        for premise_index, parent_index in enumerate(parent_indices, start=1):
            parent_text = conclusions.get(parent_index, "")
            if not parent_text:
                continue
            parent_texts.append(parent_text)
            predicates.append(
                {
                    "type": "gold_proof_premise",
                    "content": f"gold_premise(step={step_index}, premise={premise_index}, text={parent_text!r})",
                    "metadata": {
                        "derived_from": "meqa_event_chain",
                        "step_index": step_index,
                        "parent_step_index": parent_index,
                        "parent_kind": "derived_step",
                        "source_text": parent_text,
                    },
                }
            )
        predicates.append(
            {
                "type": "gold_proof_inference",
                "content": f"gold_infer(step={step_index}, query={query!r}, conclusion={conclusion!r})",
                "metadata": {
                    "derived_from": "meqa_event_chain",
                    "step_index": step_index,
                    "source_step": raw_step,
                    "event_query": query,
                    "conclusion_text": conclusion,
                    "premises": parent_texts,
                    "parent_step_indices": parent_indices,
                    "context_offset": context_offset,
                },
            }
        )
        conclusions[step_index] = conclusion
    return predicates


def pfolio_gold_predicates(premises: list[str], derivations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert official P-FOLIO human proof rows into explicit P_gold predicates."""
    predicates: list[dict[str, Any]] = []
    conclusions: dict[str, str] = {}
    for position, step in enumerate(derivations, start=1):
        step_id = _clean(step.get("id", "")) or f"D{position}"
        parent_refs = [str(ref).strip() for ref in step.get("premises_used", []) if str(ref).strip()]
        parent_texts: list[str] = []
        for premise_index, reference in enumerate(parent_refs, start=1):
            text, parent_kind = _pfolio_reference_text(reference, premises, conclusions)
            if not text:
                continue
            parent_texts.append(text)
            predicates.append(
                {
                    "type": "gold_proof_premise",
                    "content": f"gold_premise(step={step_id!r}, premise={premise_index}, text={text!r})",
                    "metadata": {
                        "derived_from": "pfolio_human_proof",
                        "step_id": step_id,
                        "premise_index": premise_index,
                        "parent_reference": reference,
                        "parent_kind": parent_kind,
                        "source_text": text,
                    },
                }
            )
        conclusion = _clean(step.get("derivation", ""))
        if not conclusion:
            continue
        rule = _clean(step.get("inference_rule", ""))
        predicates.append(
            {
                "type": "gold_proof_inference",
                "content": f"gold_infer(step={step_id!r}, conclusion={conclusion!r}, rule={rule!r})",
                "metadata": {
                    "derived_from": "pfolio_human_proof",
                    "step_id": step_id,
                    "source_text": conclusion,
                    "conclusion_text": conclusion,
                    "premises": parent_texts,
                    "parent_references": parent_refs,
                    "inference_rule": rule,
                },
            }
        )
        conclusions[step_id.upper()] = conclusion
    return predicates


def _split_meqa_step(step: str) -> tuple[str, str, int | None]:
    text = _clean(step)
    query, separator, conclusion = text.rpartition("?")
    if not separator:
        return text, "", None
    conclusion = _clean(conclusion)
    offset_match = re.search(r"@(\d+)$", conclusion)
    offset = int(offset_match.group(1)) if offset_match else None
    if offset_match:
        conclusion = _clean(conclusion[: offset_match.start()])
    return _clean(query) + "?", conclusion, offset


def _split_inference_text(text: str) -> tuple[str | None, str]:
    match = re.match(r"^(int\d+|hypothesis)\s*:\s*(.+)$", text)
    if match:
        return match.group(1), _clean(match.group(2))
    return None, _clean(text)


def _pfolio_reference_text(reference: str, premises: list[str], conclusions: dict[str, str]) -> tuple[str, str]:
    cleaned = _clean(reference).upper()
    if re.fullmatch(r"D\d+", cleaned):
        return conclusions.get(cleaned, ""), "derived_step"
    match = re.fullmatch(r"P?(\d+)", cleaned)
    if not match:
        return "", "unknown"
    index = int(match.group(1)) - 1
    return (premises[index], "original_premise") if 0 <= index < len(premises) else ("", "unknown")


def _extract_marker(text: str, marker: str) -> str:
    pattern = re.escape(marker) + r"\s*=\s*(.*?)(?=\s*;\s*\$[a-zA-Z_]+\$\s*=|$)"
    match = re.search(pattern, text)
    return _clean(match.group(1)) if match else ""


def _strip_prove_prefix(query: str) -> str:
    query = _clean(query)
    return re.sub(r"^Prove:\s*", "", query, flags=re.IGNORECASE).rstrip(".") + "." if query else ""


def _join_sections(*sections: tuple[str, str]) -> str:
    lines = []
    for title, value in sections:
        value = _clean(value)
        if value:
            lines.append(f"{title}: {value}")
    return "\n".join(lines)


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()

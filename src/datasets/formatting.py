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


def format_multihiertt_question(
    paragraphs: list[str],
    table_descriptions: dict[str, str],
    question: str,
) -> str:
    """MultiHiertt task input without gold evidence, program, or answer fields."""
    text_lines = [f"[Text {index}] {_clean(text)}" for index, text in enumerate(paragraphs) if _clean(text)]
    table_lines = [
        f"[Cell {cell_id}] {_clean(description)}"
        for cell_id, description in table_descriptions.items()
        if _clean(description)
    ]
    return _join_blocks(
        ("Text passages", "\n".join(text_lines)),
        ("Table cells", "\n".join(table_lines)),
        ("Question", _clean(question)),
        ("Task", "Answer the question from the document and show the required numerical or selection reasoning."),
    )


def format_musique_question(paragraphs: list[dict[str, Any]], question: str) -> str:
    """MuSiQue task input without answer, support labels, or gold decomposition."""
    paragraph_lines = []
    for position, paragraph in enumerate(paragraphs):
        paragraph_id = paragraph.get("idx", position)
        title = _clean(paragraph.get("title", ""))
        text = _clean(paragraph.get("paragraph_text", ""))
        if not text:
            continue
        label = f"Paragraph {paragraph_id}"
        if title:
            label += f" | {title}"
        paragraph_lines.append(f"[{label}] {text}")
    return _join_blocks(
        ("Documents", "\n".join(paragraph_lines)),
        ("Question", _clean(question)),
        ("Task", "Answer the question using the documents and make the multi-step reasoning explicit."),
    )


def format_break_drop_question(passage: str, question: str) -> str:
    """BREAK-DROP input without its answer, QDMR, operators, or references."""
    return _join_blocks(
        ("Passage", _clean(passage)),
        ("Question", _clean(question)),
        (
            "Task",
            "Answer the question using the passage and make all required filtering, "
            "comparison, aggregation, and arithmetic steps explicit.",
        ),
    )


def break_qdmr_gold_predicates(
    decomposition: list[str],
    operators: list[str],
    answer: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert official BREAK QDMR steps and the DROP answer into P_gold."""
    if len(decomposition) != len(operators):
        raise ValueError("BREAK QDMR step and operator counts differ")
    predicates = []
    reasoning = []
    for step_index, (step, operator) in enumerate(
        zip(decomposition, operators),
        start=1,
    ):
        text = _clean(step)
        dependencies = [int(reference) for reference in re.findall(r"#(\d+)", text)]
        rendered = f"Step {step_index} [{_clean(operator)}]: {text}."
        predicates.append(
            {
                "type": "gold_qdmr_inference",
                "content": rendered,
                "metadata": {
                    "derived_from": "official_break_qdmr",
                    "step_index": step_index,
                    "step_id": f"qdmr_{step_index}",
                    "operator": _clean(operator).lower(),
                    "parent_step_indices": dependencies,
                    "source_text": text,
                    "conclusion_text": rendered,
                },
            }
        )
        reasoning.append(rendered)
    predicates.append(
        {
            "type": "gold_answer",
            "content": f"answer({answer!r})",
            "metadata": {
                "derived_from": "official_drop_answer",
                "answer": answer,
            },
        }
    )
    reasoning.append(f"The answer is {answer}.")
    return predicates, reasoning


def format_cladder_question(given_info: str, question: str) -> str:
    """CLadder task input without the gold causal trace or answer."""
    return _join_blocks(
        ("Given information", _clean(given_info)),
        ("Question", _clean(question)),
        (
            "Task",
            "Determine whether the answer is Yes or No using formal causal reasoning and the supplied probabilities.",
        ),
    )


def format_math_question(problem: str) -> str:
    """MATH task input without the official solution or boxed answer."""
    return _join_blocks(
        ("Problem", _clean(problem)),
        ("Task", "Solve the problem exactly and provide the final answer in a directly usable form."),
    )


def format_r4c_question(context: list[list[Any]], question: str) -> str:
    """R4C task input without supporting-fact labels or reference derivations."""
    return _format_multidocument_question(
        context,
        question,
        "Answer the question using the documents and make the cross-document reasoning explicit.",
    )


def format_two_wiki_question(context: list[list[Any]], question: str) -> str:
    """2Wiki task input without official support labels, evidences, or answer."""
    return _format_multidocument_question(
        context,
        question,
        "Answer the question using the documents and make every evidence hop explicit.",
    )


def format_hover_question(documents: list[tuple[str, str]], claim: str) -> str:
    """HoVer input with mixed evidence and retrieved distractor documents."""
    document_lines = [
        f"[Document {index} | {_clean(title)}] {_clean(text)}"
        for index, (title, text) in enumerate(documents)
        if _clean(text)
    ]
    return _join_blocks(
        ("Documents", "\n".join(document_lines)),
        ("Claim", _clean(claim)),
        (
            "Task",
            "Determine whether the claim is Supported or Not Supported using the documents, "
            "and make the multi-hop verification chain explicit.",
        ),
    )


def format_feverous_question(context_blocks: list[str], claim: str) -> str:
    """FEVEROUS input with text windows and complete relevant tables."""
    rendered_context = "\n\n".join(
        str(block).strip() for block in context_blocks if str(block).strip()
    )
    return _join_blocks(
        ("Wikipedia evidence environment", rendered_context),
        ("Claim", _clean(claim)),
        (
            "Task",
            "Determine whether the claim is Supports or Refutes using the text and tables, "
            "and make all cross-source, lookup, comparison, and numerical steps explicit.",
        ),
    )


def format_boardgameqa_question(
    facts: str,
    rules: str,
    preferences: str,
    question: str,
) -> str:
    """BoardgameQA input without its label or official proof annotation."""
    return _join_blocks(
        ("Facts", _clean(facts)),
        ("Rules", _clean(rules)),
        ("Rule preferences", _clean(preferences)),
        ("Question", _clean(question)),
        (
            "Task",
            "Resolve the rules and their preferences, determine whether the queried statement follows, "
            "and answer Yes or No with the derivation.",
        ),
    )


def format_clutrr_kinship_question(story: str, query: tuple[str, str]) -> str:
    """CLUTRR input without its target relation or structured proof."""
    reference_person, queried_person = query
    return _join_blocks(
        ("Family story", _clean(story)),
        (
            "Question",
            f"What is the kinship relation of {queried_person} to {reference_person}?",
        ),
        (
            "Task",
            "Infer the single most specific kinship relation supported by the family story.",
        ),
    )


def format_finqa_question(
    pre_text: list[str],
    table: list[list[Any]],
    post_text: list[str],
    question: str,
) -> str:
    """FinQA input containing the full public report, table, and question only."""
    text_lines = []
    for index, paragraph in enumerate([*pre_text, *post_text]):
        cleaned = _clean(paragraph)
        if cleaned and cleaned != ".":
            text_lines.append(f"[Text {index}] {cleaned}")

    table_lines = []
    for row_index, row in enumerate(table):
        cells = [_clean(cell) for cell in row]
        table_lines.append(f"[Row {row_index}] " + " | ".join(cells))

    return _join_blocks(
        ("Report text", "\n".join(text_lines)),
        ("Financial table", "\n".join(table_lines)),
        ("Question", _clean(question)),
        (
            "Task",
            "Answer the question from the report and table, making every required numerical or logical operation explicit.",
        ),
    )


def boardgameqa_query(example: str) -> str:
    """Extract the public query from an official BoardgameQA example string."""
    marker = "Based on the game state and the rules and preferences,"
    text = _clean(example)
    position = text.rfind(marker)
    if position < 0:
        raise ValueError("BoardgameQA example has no query marker")
    query = text[position + len(marker) :].strip()
    if not query:
        raise ValueError("BoardgameQA example has an empty query")
    return query


def _format_multidocument_question(context: list[list[Any]], question: str, task: str) -> str:
    documents = []
    for index, item in enumerate(context):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Invalid multi-document context item at index {index}")
        title, sentences = item
        text = _clean(" ".join(str(sentence) for sentence in (sentences or [])))
        if text:
            documents.append(f"[Document {index} | {_clean(title)}] {text}")
    return _join_blocks(
        ("Documents", "\n".join(documents)),
        ("Question", _clean(question)),
        ("Task", task),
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
    """Render only the benchmark proof evidence, excluding serialized auxiliaries."""
    predicates = proofwriter_gold_predicates(parsed)
    steps = [
        _clean((predicate.get("metadata") or {}).get("source_text"))
        for predicate in predicates
        if "answer" not in str(predicate.get("type") or "").lower()
    ]
    answer = _clean(parsed.get("answer", ""))
    if answer:
        steps.append(f"The answer is {answer}.")
    return [step for step in steps if step]


def proofwriter_gold_predicates(parsed: dict[str, str]) -> list[dict[str, Any]]:
    """Convert the official linear proof into dataset-side gold predicates.

    ProofWriter serializes a target proof with references such as ``sent3`` and
    rule applications such as ``# sent8%int1``. The local release also appends
    a malformed ``with int1: ...`` section in which every intermediate label is
    named ``int1``. That suffix is not needed to identify the official proof
    evidence, so this parser uses only the proof body before ``; with``.
    """
    proof = _clean(parsed.get("proof", ""))
    proof_body = re.split(r"\s*;\s*with\s+", proof, maxsplit=1, flags=re.IGNORECASE)[0]
    context_sentences = _proofwriter_context_sentences(parsed.get("context", ""))
    references = list(dict.fromkeys(re.findall(r"\bsent\d+\b", proof_body, flags=re.IGNORECASE)))

    predicates: list[dict[str, Any]] = []
    for position, raw_reference in enumerate(references, start=1):
        reference = raw_reference.lower()
        source_text = _clean(context_sentences.get(reference, ""))
        if not source_text:
            continue
        is_rule = _is_proofwriter_rule(source_text)
        predicates.append(
            {
                "type": "gold_proof_inference" if is_rule else "gold_proof_premise",
                "content": (
                    f"gold_rule_application(reference={reference!r}, rule={source_text!r})"
                    if is_rule
                    else f"gold_premise(reference={reference!r}, text={source_text!r})"
                ),
                "metadata": {
                    "derived_from": "proofwriter_official_proof",
                    "proof_reference": reference,
                    "proof_position": position,
                    "source_text": source_text,
                    "conclusion_text": source_text if is_rule else None,
                    "proof_node_kind": "rule_application" if is_rule else "stated_fact",
                },
            }
        )

    predicates.sort(
        key=lambda predicate: "inference" in str(predicate.get("type") or "").lower()
    )

    answer = _clean(parsed.get("answer", ""))
    if answer:
        predicates.append(
            {
                "type": "gold_answer",
                "content": f"answer({answer!r})",
                "metadata": {
                    "derived_from": "proofwriter_official_answer",
                    "answer": answer,
                },
            }
        )
    return predicates


def _proofwriter_context_sentences(context: Any) -> dict[str, str]:
    text = str(context or "")
    matches = list(re.finditer(r"\b(sent\d+):\s*", text, flags=re.IGNORECASE))
    return {
        match.group(1).lower(): _clean(
            text[match.end() : matches[index + 1].start() if index + 1 < len(matches) else len(text)]
        )
        for index, match in enumerate(matches)
    }


def _is_proofwriter_rule(sentence: str) -> bool:
    text = f" {_clean(sentence).lower()} "
    return (
        text.strip().startswith(("if ", "all "))
        or " then " in text
        or any(marker in text for marker in (" something ", " someone ", " things ", " people "))
    )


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


def multihiertt_gold_predicates(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Build P_gold only from official MultiHiertt evidence and program annotations."""
    qa = row.get("qa") or {}
    paragraphs = row.get("paragraphs") or []
    table_descriptions = row.get("table_description") or {}
    predicates: list[dict[str, Any]] = []
    seen_evidence: set[tuple[str, str]] = set()

    for raw_index in qa.get("text_evidence") or []:
        index = int(raw_index)
        if not 0 <= index < len(paragraphs):
            raise ValueError(f"Invalid MultiHiertt text evidence index: {raw_index}")
        text = _clean(paragraphs[index])
        key = ("text", str(index))
        if text and key not in seen_evidence:
            seen_evidence.add(key)
            predicates.append(_gold_evidence_predicate("multihiertt", "text", str(index), text))

    for raw_cell_id in qa.get("table_evidence") or []:
        cell_id = str(raw_cell_id)
        if cell_id not in table_descriptions:
            raise ValueError(f"Unknown MultiHiertt table evidence id: {cell_id}")
        text = _clean(table_descriptions[cell_id])
        key = ("table_cell", cell_id)
        if text and key not in seen_evidence:
            seen_evidence.add(key)
            predicates.append(_gold_evidence_predicate("multihiertt", "table_cell", cell_id, text))

    program_steps = parse_multihiertt_program(_clean(qa.get("program", "")))
    reasoning_steps: list[str] = []
    for step in program_steps:
        conclusion = step["conclusion_text"]
        reasoning_steps.append(f"Step {step['step_index']}: {conclusion}")
        predicates.append(
            {
                "type": "gold_program_inference",
                "content": f"gold_infer(step={step['step_index']}, conclusion={conclusion!r})",
                "metadata": {
                    "derived_from": "multihiertt_official_program",
                    **step,
                },
            }
        )

    answer = _clean(qa.get("answer", ""))
    if not program_steps and answer:
        predicates.append(
            {
                "type": "gold_answer",
                "content": f"answer({answer!r})",
                "metadata": {
                    "derived_from": "multihiertt_official_answer",
                    "answer": answer,
                },
            }
        )
        reasoning_steps = [f"The answer selected from the supporting evidence is {answer}."]
    return predicates, reasoning_steps


def parse_multihiertt_program(program: str) -> list[dict[str, Any]]:
    """Parse and execute the complete official MultiHiertt program language."""
    if not program:
        return []
    matches = list(re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\(([^()]*)\)", program))
    residual = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\(([^()]*)\)", "", program)
    if not matches or residual.strip(" ,"):
        raise ValueError(f"Invalid MultiHiertt program: {program}")

    outputs: list[float] = []
    steps: list[dict[str, Any]] = []
    for zero_index, match in enumerate(matches):
        operation = match.group(1).lower()
        raw_arguments = [_clean(value) for value in match.group(2).split(",")]
        if len(raw_arguments) != 2:
            raise ValueError(f"MultiHiertt operation requires two arguments: {match.group(0)}")
        resolved = [_multihiertt_argument(value, outputs) for value in raw_arguments]
        result = _multihiertt_operation(operation, resolved[0], resolved[1])
        outputs.append(result)
        parent_steps = [int(value[1:]) + 1 for value in raw_arguments if re.fullmatch(r"#\d+", value)]
        expression = _multihiertt_expression(operation, resolved[0], resolved[1], result)
        steps.append(
            {
                "step_index": zero_index + 1,
                "operation": operation,
                "arguments": raw_arguments,
                "resolved_arguments": resolved,
                "parent_step_indices": parent_steps,
                "numeric_value": result,
                "conclusion_text": expression,
            }
        )
    return steps


def musique_gold_predicates(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Build P_gold from MuSiQue's official decomposition and support annotations."""
    decomposition = row.get("question_decomposition") or []
    paragraphs = {int(item["idx"]): item for item in row.get("paragraphs") or []}
    predicates: list[dict[str, Any]] = []
    reasoning_steps: list[str] = []
    answers: dict[int, str] = {}

    for step_index, step in enumerate(decomposition, start=1):
        support_index = int(step["paragraph_support_idx"])
        support = paragraphs.get(support_index)
        if support is None or not support.get("is_supporting"):
            raise ValueError(f"MuSiQue step {step_index} has invalid support index {support_index}")
        answer = _clean(step.get("answer", ""))
        if not answer:
            raise ValueError(f"MuSiQue step {step_index} has no answer")
        raw_question = _clean(step.get("question", ""))
        parent_indices = [int(value) for value in re.findall(r"#(\d+)", raw_question)]
        for parent_index in parent_indices:
            if parent_index not in answers:
                raise ValueError(f"MuSiQue step {step_index} has unresolved parent #{parent_index}")
        resolved_question = re.sub(r"#(\d+)", lambda match: answers[int(match.group(1))], raw_question)
        evidence_text, selection = _musique_evidence_sentence(
            _clean(support.get("paragraph_text", "")),
            answer,
        )
        predicates.append(
            {
                "type": "gold_evidence_premise",
                "content": f"gold_premise(step={step_index}, text={evidence_text!r})",
                "metadata": {
                    "derived_from": "musique_official_supporting_paragraph",
                    "step_index": step_index,
                    "evidence_type": "supporting_paragraph_sentence",
                    "source_id": str(support_index),
                    "source_title": _clean(support.get("title", "")),
                    "source_text": evidence_text,
                    "evidence_selection": selection,
                },
            }
        )
        conclusion = f"The answer to '{resolved_question}' is '{answer}'."
        predicates.append(
            {
                "type": "gold_decomposition_inference",
                "content": f"gold_infer(step={step_index}, conclusion={conclusion!r})",
                "metadata": {
                    "derived_from": "musique_official_question_decomposition",
                    "step_index": step_index,
                    "source_step_id": step.get("id"),
                    "source_question": raw_question,
                    "resolved_question": resolved_question,
                    "answer": answer,
                    "parent_step_indices": parent_indices,
                    "supporting_paragraph_idx": support_index,
                    "conclusion_text": conclusion,
                },
            }
        )
        answers[step_index] = answer
        reasoning_steps.append(conclusion)
    return predicates, reasoning_steps


def r4c_gold_predicates(
    reference: list[Any],
    context: list[list[Any]],
    answer: str,
    reference_index: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build P_gold from one official human R4C derivation and its linked facts."""
    context_map = {str(title): list(sentences or []) for title, sentences in context}
    predicates: list[dict[str, Any]] = []
    reasoning_steps: list[str] = []
    for derivation_index, raw_step in enumerate(reference, start=1):
        if not isinstance(raw_step, list) or len(raw_step) != 3:
            raise ValueError(f"Invalid R4C derivation step {derivation_index}")
        title, sentence_id, triple = raw_step
        if not isinstance(triple, list) or len(triple) != 3:
            raise ValueError(f"Invalid R4C relational fact at step {derivation_index}")
        title = str(title)
        sentence_id = int(sentence_id)
        sentences = context_map.get(title)
        if sentences is None or not 0 <= sentence_id < len(sentences):
            raise ValueError(f"R4C step {derivation_index} has unresolved supporting fact {title}:{sentence_id}")
        support_text = _clean(sentences[sentence_id])
        head, relation, tail = (_clean(value) for value in triple)
        if not support_text or not head or not relation or not tail:
            raise ValueError(f"R4C step {derivation_index} contains empty gold content")
        relation_text = _clean(f"{head} {relation} {tail}.")
        premise_step = 2 * derivation_index - 1
        inference_step = 2 * derivation_index
        predicates.append(
            {
                "type": "gold_evidence_premise",
                "content": f"gold_premise(step={premise_step}, text={support_text!r})",
                "metadata": {
                    "derived_from": "r4c_official_supporting_fact",
                    "gold_reference_id": f"ref{reference_index}",
                    "derivation_step": derivation_index,
                    "step_index": premise_step,
                    "source_title": title,
                    "source_sentence_id": sentence_id,
                    "source_text": support_text,
                },
            }
        )
        predicates.append(
            {
                "type": "gold_derivation_inference",
                "content": f"gold_infer(step={inference_step}, conclusion={relation_text!r})",
                "metadata": {
                    "derived_from": "r4c_official_human_derivation",
                    "gold_reference_id": f"ref{reference_index}",
                    "derivation_step": derivation_index,
                    "step_index": inference_step,
                    "head": head,
                    "relation": relation,
                    "tail": tail,
                    "parent_step_indices": [premise_step],
                    "conclusion_text": relation_text,
                },
            }
        )
        reasoning_steps.append(relation_text)

    final_step = 2 * len(reference) + 1
    final_text = f"Therefore, the answer is {_clean(answer)}."
    predicates.append(
        {
            "type": "gold_answer_inference",
            "content": f"gold_infer(step={final_step}, conclusion={final_text!r})",
            "metadata": {
                "derived_from": "r4c_official_answer",
                "gold_reference_id": f"ref{reference_index}",
                "step_index": final_step,
                "answer": _clean(answer),
                "parent_step_indices": [2 * index for index in range(1, len(reference) + 1)],
                "conclusion_text": final_text,
            },
        }
    )
    reasoning_steps.append(final_text)
    return predicates, reasoning_steps


def hover_gold_predicates(
    supporting_facts: list[dict[str, Any]],
    claim: str,
    answer: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert official HoVer supporting sentences and verdict into P_gold."""
    predicates: list[dict[str, Any]] = []
    reasoning_steps: list[str] = []
    seen: set[tuple[str, int]] = set()
    for fact in supporting_facts:
        title = _clean(fact.get("title", ""))
        sentence_id = int(fact.get("sentence_id", -1))
        evidence_text = _clean(fact.get("text", ""))
        if not title or sentence_id < 0 or not evidence_text:
            raise ValueError(f"Invalid resolved HoVer supporting fact: {fact}")
        if (title, sentence_id) in seen:
            continue
        seen.add((title, sentence_id))
        step_index = len(predicates) + 1
        predicates.append(
            {
                "type": "gold_evidence_premise",
                "content": f"gold_premise(step={step_index}, text={evidence_text!r})",
                "metadata": {
                    "derived_from": "hover_official_supporting_fact",
                    "step_index": step_index,
                    "source_title": title,
                    "source_sentence_id": sentence_id,
                    "source_text": evidence_text,
                    "sentence_resolver": fact.get("resolver"),
                },
            }
        )
        reasoning_steps.append(evidence_text)

    verdict = _clean(answer)
    final_text = f"The evidence establishes that the claim is {verdict}."
    predicates.append(
        {
            "type": "gold_answer",
            "content": f"answer({verdict!r})",
            "metadata": {
                "derived_from": "hover_official_label",
                "answer": verdict,
                "claim": _clean(claim),
                "parent_step_indices": list(range(1, len(predicates) + 1)),
                "conclusion_text": final_text,
            },
        }
    )
    reasoning_steps.append(final_text)
    return predicates, reasoning_steps


def feverous_gold_predicates(
    evidence_units: list[dict[str, Any]],
    claim: str,
    answer: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert one official FEVEROUS evidence set and verdict into P_gold."""
    predicates: list[dict[str, Any]] = []
    reasoning_steps: list[str] = []
    seen_ids: set[str] = set()
    for unit in evidence_units:
        evidence_id = _clean(unit.get("evidence_id", ""))
        evidence_text = _clean(unit.get("text", ""))
        if not evidence_id or not evidence_text:
            raise ValueError(f"Invalid resolved FEVEROUS evidence unit: {unit}")
        if evidence_id in seen_ids:
            continue
        seen_ids.add(evidence_id)
        step_index = len(predicates) + 1
        predicates.append(
            {
                "type": "gold_evidence_premise",
                "content": f"gold_premise(step={step_index}, text={evidence_text!r})",
                "metadata": {
                    "derived_from": "feverous_official_evidence",
                    "step_index": step_index,
                    "source_id": evidence_id,
                    "source_title": unit.get("title"),
                    "evidence_type": unit.get("evidence_type"),
                    "source_text": evidence_text,
                    "context_ids": list(unit.get("context_ids") or []),
                },
            }
        )
        reasoning_steps.append(evidence_text)

    verdict = _clean(answer)
    final_text = f"The evidence establishes that the claim is {verdict}."
    predicates.append(
        {
            "type": "gold_answer",
            "content": f"answer({verdict!r})",
            "metadata": {
                "derived_from": "feverous_official_label",
                "answer": verdict,
                "claim": _clean(claim),
                "parent_step_indices": list(range(1, len(predicates) + 1)),
                "conclusion_text": final_text,
            },
        }
    )
    reasoning_steps.append(final_text)
    return predicates, reasoning_steps


def two_wiki_gold_predicates(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Build P_gold from official 2Wiki supporting facts and evidence triples."""
    context = list(row.get("context") or [])
    context_map = {str(title): list(sentences or []) for title, sentences in context}
    predicates: list[dict[str, Any]] = []
    reasoning_steps: list[str] = []
    seen_supports: set[tuple[str, int]] = set()
    for support_index, raw_support in enumerate(row.get("supporting_facts") or [], start=1):
        if not isinstance(raw_support, list) or len(raw_support) != 2:
            raise ValueError(f"Invalid 2Wiki supporting fact at index {support_index}")
        title, sentence_id = str(raw_support[0]), int(raw_support[1])
        key = (title, sentence_id)
        if key in seen_supports:
            continue
        seen_supports.add(key)
        sentences = context_map.get(title)
        if sentences is None or not 0 <= sentence_id < len(sentences):
            raise ValueError(f"2Wiki has unresolved supporting fact {title}:{sentence_id}")
        support_text = _clean(sentences[sentence_id])
        predicates.append(
            {
                "type": "gold_evidence_premise",
                "content": f"gold_premise(step={support_index}, text={support_text!r})",
                "metadata": {
                    "derived_from": "2wiki_official_supporting_fact",
                    "step_index": support_index,
                    "source_title": title,
                    "source_sentence_id": sentence_id,
                    "source_text": support_text,
                },
            }
        )

    evidence_offset = len(predicates)
    for evidence_index, triple in enumerate(row.get("evidences") or [], start=1):
        if not isinstance(triple, list) or len(triple) != 3:
            raise ValueError(f"Invalid 2Wiki evidence triple at index {evidence_index}")
        subject, relation, obj = (_clean(value) for value in triple)
        if not subject or not relation or not obj:
            raise ValueError(f"2Wiki evidence triple {evidence_index} contains empty content")
        text = _clean(f"{subject} {relation} {obj}.")
        step_index = evidence_offset + evidence_index
        predicates.append(
            {
                "type": "gold_evidence_inference",
                "content": f"gold_infer(step={step_index}, conclusion={text!r})",
                "metadata": {
                    "derived_from": "2wiki_official_evidence_path",
                    "evidence_index": evidence_index,
                    "step_index": step_index,
                    "subject": subject,
                    "relation": relation,
                    "object": obj,
                    "conclusion_text": text,
                },
            }
        )
        reasoning_steps.append(text)

    answer = _clean(row.get("answer", ""))
    if not answer:
        raise ValueError("2Wiki row has no gold answer")
    final_step = len(predicates) + 1
    final_text = f"Therefore, the answer is {answer}."
    predicates.append(
        {
            "type": "gold_answer_inference",
            "content": f"gold_infer(step={final_step}, conclusion={final_text!r})",
            "metadata": {
                "derived_from": "2wiki_official_answer",
                "step_index": final_step,
                "answer": answer,
                "parent_step_indices": list(range(evidence_offset + 1, final_step)),
                "conclusion_text": final_text,
            },
        }
    )
    reasoning_steps.append(final_text)
    return predicates, reasoning_steps


def cladder_gold_predicates(reasoning: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert CLadder's official structured causal trace into P_gold."""
    expected = [f"step{index}" for index in range(6)] + ["end"]
    if any(key not in reasoning for key in expected):
        missing = [key for key in expected if key not in reasoning]
        raise ValueError(f"CLadder reasoning is missing steps: {missing}")

    predicates: list[dict[str, Any]] = []
    reasoning_steps: list[str] = []
    unit_index = 0
    for proof_step in expected:
        raw_text = str(reasoning[proof_step]).strip()
        if not raw_text:
            raise ValueError(f"CLadder reasoning step is empty: {proof_step}")
        reasoning_steps.append(_clean(raw_text))
        units = _cladder_step_units(proof_step, raw_text)
        kind = "inference" if proof_step in {"step3", "step5", "end"} else "premise"
        for local_index, text in enumerate(units, start=1):
            unit_index += 1
            metadata = {
                "derived_from": "cladder_official_reasoning",
                "proof_step": proof_step,
                "proof_step_unit": local_index,
                "step_index": unit_index,
                "semantic_role": _cladder_semantic_role(proof_step),
            }
            if kind == "inference":
                metadata["conclusion_text"] = text
                predicates.append(
                    {
                        "type": "gold_causal_inference",
                        "content": f"gold_infer(step={unit_index}, conclusion={text!r})",
                        "metadata": metadata,
                    }
                )
            else:
                metadata["source_text"] = text
                predicates.append(
                    {
                        "type": "gold_causal_premise",
                        "content": f"gold_premise(step={unit_index}, text={text!r})",
                        "metadata": metadata,
                    }
                )
    return predicates, reasoning_steps


def math_gold_predicates(solution: str, answer: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Mechanically split the official MATH solution into ordered gold steps."""
    units = math_solution_steps(solution)
    if not units:
        raise ValueError("MATH official solution produced no reasoning units")
    predicates = []
    for step_index, text in enumerate(units, start=1):
        metadata = {
            "derived_from": "math_official_solution",
            "proof_step": f"solution_step_{step_index}",
            "step_index": step_index,
            "conclusion_text": text,
        }
        if step_index == len(units):
            metadata["answer"] = answer
        predicates.append(
            {
                "type": "gold_math_inference",
                "content": f"gold_infer(step={step_index}, conclusion={text!r})",
                "metadata": metadata,
            }
        )
    return predicates, units


def math_solution_steps(solution: str) -> list[str]:
    """Split prose and displayed derivations without interpreting their mathematics."""
    text = str(solution or "").replace("\r", "\n").strip()
    text = re.sub(r"\[asy\].*?\[/asy\]", " ", text, flags=re.DOTALL)
    text = re.sub(r"\\tag\{[^{}]*\}", " ", text)
    text = re.sub(r"\\(?:begin|end)\{(?:align\*?|aligned|gather\*?|equation\*?)\}", " ", text)
    text = re.sub(
        r"\\(?:begin|end)\{(?:tabular|array)\}(?:\{[^{}]*\})?", " ", text
    )
    text = re.sub(r"\\hline|\\vspace\{[^{}]*\}", " ", text)
    text = re.sub(r"\\\\(?:\s*\[[^\]]*\])?", "\n", text)
    units: list[str] = []
    for block in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9$\\])", text):
        block = _clean(block)
        if not block:
            continue
        pieces = re.split(r";\s+(?=[A-Z0-9$\\])", block) if len(block) > 600 else [block]
        units.extend(_clean(piece) for piece in pieces if _clean(piece))
    return units


def extract_math_boxed_answer(solution: str) -> str:
    """Return the final balanced-brace boxed/fbox value from an official solution."""
    candidates: list[tuple[int, str]] = []
    for marker in ("\\boxed{", "\\fbox{"):
        start = 0
        while True:
            marker_index = solution.find(marker, start)
            if marker_index < 0:
                break
            content_start = marker_index + len(marker)
            depth = 1
            index = content_start
            while index < len(solution) and depth:
                if solution[index] == "{":
                    depth += 1
                elif solution[index] == "}":
                    depth -= 1
                index += 1
            if depth == 0:
                candidates.append((marker_index, solution[content_start : index - 1].strip()))
            start = content_start
    if not candidates:
        raise ValueError("MATH solution has no balanced boxed answer")
    answer = max(candidates, key=lambda item: item[0])[1]
    if not answer:
        raise ValueError("MATH boxed answer is empty")
    return answer


def _cladder_step_units(proof_step: str, text: str) -> list[str]:
    if proof_step == "step0":
        return [_clean(part) for part in text.split(";") if _clean(part)]
    if proof_step == "step1":
        return [_clean(part) for part in text.split(",") if _clean(part)]
    if proof_step == "step4":
        return [_clean(part) for part in text.splitlines() if _clean(part)]
    return [_clean(text)]


def _cladder_semantic_role(proof_step: str) -> str:
    return {
        "step0": "variable_definition",
        "step1": "causal_graph",
        "step2": "formal_query",
        "step3": "identified_estimand",
        "step4": "observed_probability",
        "step5": "numeric_evaluation",
        "end": "final_sign_test",
    }[proof_step]


def _gold_evidence_predicate(dataset: str, evidence_type: str, source_id: str, text: str) -> dict[str, Any]:
    return {
        "type": "gold_evidence_premise",
        "content": f"gold_premise(source={source_id!r}, text={text!r})",
        "metadata": {
            "derived_from": f"{dataset}_official_evidence",
            "evidence_type": evidence_type,
            "source_id": source_id,
            "source_text": text,
        },
    }


def _multihiertt_argument(value: str, outputs: list[float]) -> float:
    if re.fullmatch(r"#\d+", value):
        index = int(value[1:])
        if not 0 <= index < len(outputs):
            raise ValueError(f"Unresolved or forward MultiHiertt program reference: {value}")
        return outputs[index]
    if value.startswith("const_"):
        return float(value.removeprefix("const_"))
    if value.endswith("%"):
        return float(value[:-1]) / 100.0
    return float(value.replace(",", ""))


def _multihiertt_operation(operation: str, left: float, right: float) -> float:
    if operation == "add":
        return left + right
    if operation == "subtract":
        return left - right
    if operation == "multiply":
        return left * right
    if operation == "divide":
        if right == 0:
            raise ValueError("Division by zero in MultiHiertt gold program")
        return left / right
    if operation == "exp":
        return left**right
    raise ValueError(f"Unsupported MultiHiertt operation: {operation}")


def _multihiertt_expression(operation: str, left: float, right: float, result: float) -> str:
    symbol = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "^"}[operation]
    return f"{_format_number(left)} {symbol} {_format_number(right)} = {_format_number(result)}"


def _format_number(value: float) -> str:
    return f"{value:.12g}"


def _musique_evidence_sentence(paragraph: str, answer: str) -> tuple[str, str]:
    if not paragraph:
        raise ValueError("MuSiQue supporting paragraph is empty")
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", paragraph)
        if part.strip()
    ]
    normalized_answer = _normalize_match_text(answer)
    matching = [sentence for sentence in sentences if normalized_answer in _normalize_match_text(sentence)]
    if matching:
        return matching[0], "first_answer_containing_sentence"
    return paragraph, "full_supporting_paragraph_answer_not_found"


def _normalize_match_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def _join_blocks(*sections: tuple[str, str]) -> str:
    blocks = []
    for title, value in sections:
        value = str(value).strip()
        if value:
            blocks.append(f"{title}:\n{value}")
    return "\n\n".join(blocks)

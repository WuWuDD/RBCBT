import json
import math
import re
from pathlib import Path
from typing import Any

from src.datasets.formatting import format_finqa_question
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.utils.io import write_jsonl


_STANDARD_OPERATIONS = {"add", "subtract", "multiply", "divide", "exp", "greater"}
_TABLE_OPERATIONS = {"table_max", "table_min", "table_sum", "table_average"}


def parse_finqa_program(program: str) -> list[dict[str, Any]]:
    """Parse FinQA's flat official program and validate backward references."""
    chunks = _split_top_level(program)
    steps = []
    for step_index, chunk in enumerate(chunks, start=1):
        match = re.fullmatch(r"([a-z_]+)\s*\((.*)\)", chunk.strip())
        if match is None:
            raise ValueError(f"Invalid FinQA program step: {chunk}")
        operation = match.group(1)
        if operation not in _STANDARD_OPERATIONS | _TABLE_OPERATIONS:
            raise ValueError(f"Unsupported FinQA operation: {operation}")
        arguments = [part.strip() for part in match.group(2).split(",", maxsplit=1)]
        if len(arguments) != 2 or not all(arguments):
            raise ValueError(f"FinQA operation requires two arguments: {chunk}")
        parents = []
        for argument in arguments:
            if re.fullmatch(r"#\d+", argument):
                parent = int(argument[1:]) + 1
                if parent >= step_index:
                    raise ValueError(f"FinQA program has a non-backward reference: {argument}")
                parents.append(parent)
        steps.append(
            {
                "step_index": step_index,
                "operation": operation,
                "arguments": arguments,
                "parent_program_steps": parents,
            }
        )
    return steps


def finqa_gold_predicates(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Build P_gold from official supporting facts and operation annotations."""
    qa = dict(row.get("qa") or {})
    program_steps = parse_finqa_program(str(qa.get("program") or ""))
    annotated_steps = list(qa.get("steps") or [])
    if len(program_steps) != len(annotated_steps):
        raise ValueError("FinQA program and annotated step counts differ")

    predicates: list[dict[str, Any]] = []
    reasoning: list[str] = []
    for evidence_index, (source_id, source_text) in enumerate(
        (qa.get("gold_inds") or {}).items(), start=1
    ):
        text = _clean(source_text)
        if not text:
            raise ValueError(f"FinQA gold evidence is empty: {source_id}")
        evidence_type = "table_row" if str(source_id).startswith("table_") else "report_text"
        predicates.append(
            {
                "type": "gold_evidence_premise",
                "content": text,
                "metadata": {
                    "derived_from": "official_finqa_gold_inds",
                    "step_index": evidence_index,
                    "source_id": str(source_id),
                    "evidence_type": evidence_type,
                    "source_text": text,
                },
            }
        )
        reasoning.append(text)

    evidence_count = len(predicates)
    results: list[str] = []
    for parsed, annotated in zip(program_steps, annotated_steps):
        result = _clean(annotated.get("res"))
        if not result:
            raise ValueError(f"FinQA operation has no annotated result: {annotated}")
        resolved = [
            results[int(argument[1:])] if re.fullmatch(r"#\d+", argument) else argument
            for argument in parsed["arguments"]
        ]
        conclusion = _operation_text(parsed["operation"], resolved, result)
        global_step = evidence_count + parsed["step_index"]
        predicates.append(
            {
                "type": "gold_program_inference",
                "content": conclusion,
                "metadata": {
                    "derived_from": "official_finqa_program_and_steps",
                    "step_index": global_step,
                    "program_step_index": parsed["step_index"],
                    "operation": parsed["operation"],
                    "arguments": parsed["arguments"],
                    "resolved_arguments": resolved,
                    "result": result,
                    "parent_step_indices": [
                        evidence_count + parent for parent in parsed["parent_program_steps"]
                    ],
                    "conclusion_text": conclusion,
                },
            }
        )
        results.append(result)
        reasoning.append(conclusion)
    return predicates, reasoning


def build_finqa_hard(raw_dir: Path, output: Path, limit: int = 650) -> int:
    """Merge labeled splits and select complex validated official programs."""
    candidates = []
    seen_ids: set[str] = set()
    source_order = 0
    for split in ("train", "dev", "test"):
        source = raw_dir / f"{split}.json"
        if not source.exists():
            raise FileNotFoundError(f"Missing official FinQA split: {source}")
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"FinQA split must contain a JSON list: {source}")
        for source_index, raw in enumerate(data):
            source_order += 1
            source_id = str(raw.get("id") or "").strip()
            if not source_id or source_id in seen_ids:
                raise ValueError(f"Missing or duplicate FinQA id: {source_id}")
            seen_ids.add(source_id)
            qa = dict(raw.get("qa") or {})
            question = _clean(qa.get("question"))
            answer = _clean(qa.get("answer"))
            if not question or not answer:
                continue
            try:
                program_steps = parse_finqa_program(str(qa.get("program") or ""))
                if len(program_steps) < 3:
                    continue
                execution_result = evaluate_finqa_program(program_steps, list(raw.get("table") or []))
                if not _execution_matches(execution_result, qa.get("exe_ans")):
                    continue
                predicates, reasoning = finqa_gold_predicates(raw)
            except (ArithmeticError, KeyError, TypeError, ValueError):
                continue

            canonical = build_p_gold_from_raw("finqa_hard", predicates, answer)
            if not canonical or sum(
                item["metadata"]["is_final_answer"] for item in canonical
            ) != 1:
                continue
            evidence_ids = list((qa.get("gold_inds") or {}).keys())
            has_text = any(str(value).startswith("text_") for value in evidence_ids)
            has_table = any(str(value).startswith("table_") for value in evidence_ids)
            operation_types = sorted({step["operation"] for step in program_steps})
            metadata = {
                "source_dataset": "finqa",
                "source_file": str(source.relative_to(output.parents[1])),
                "source_split": split,
                "source_id": source_id,
                "source_index": source_index,
                "report_file": raw.get("filename"),
                "program_step_count": len(program_steps),
                "operation_type_count": len(operation_types),
                "operation_types": operation_types,
                "gold_evidence_count": len(evidence_ids),
                "has_text_evidence": has_text,
                "has_table_evidence": has_table,
                "has_hybrid_evidence": has_text and has_table,
                "p_gold_source": "official_finqa_gold_inds_and_program",
                "canonical_p_gold_count": len(canonical),
                "program_execution_validated": True,
                "predicate_eval_eligible": True,
            }
            normalized = {
                "id": f"finqa_{source_id}",
                "dataset": "finqa_hard",
                "question": format_finqa_question(
                    list(raw.get("pre_text") or []),
                    list(raw.get("table") or []),
                    list(raw.get("post_text") or []),
                    question,
                ),
                "choices": None,
                "gold_answer": answer,
                "gold_reasoning": reasoning,
                "gold_predicates": predicates,
                "metadata": metadata,
            }
            rank_key = (
                -len(program_steps),
                -len(canonical),
                -(has_text and has_table),
                -len(operation_types),
                -len(evidence_ids),
                source_order,
            )
            candidates.append((rank_key, normalized))

    candidates.sort(key=lambda item: item[0])
    if len(candidates) < limit:
        raise ValueError(f"Only {len(candidates)} validated FinQA hard candidates; requested {limit}")
    selected = []
    for rank, (_, row) in enumerate(candidates[:limit], start=1):
        row["metadata"]["hard_selection"] = {
            "minimum_program_steps": 3,
            "ranked_by": "program_steps_then_p_gold_then_hybrid_evidence_then_operation_types_then_evidence_count",
            "rank": rank,
            "candidate_pool_size": len(candidates),
        }
        selected.append(row)
    write_jsonl(output, selected)
    return len(selected)


def evaluate_finqa_program(steps: list[dict[str, Any]], table: list[list[Any]]) -> Any:
    """Execute an official FinQA program using the benchmark evaluator semantics."""
    outputs: list[Any] = []
    table_rows = {str(row[0]): list(row[1:]) for row in table if row}
    for step in steps:
        operation = step["operation"]
        raw_arguments = step["arguments"]
        if operation in _TABLE_OPERATIONS:
            row_name = raw_arguments[0]
            if row_name not in table_rows:
                raise ValueError(f"Unknown FinQA table row: {row_name}")
            values = [_finqa_number(value) for value in table_rows[row_name]]
            if operation == "table_max":
                result = max(values)
            elif operation == "table_min":
                result = min(values)
            elif operation == "table_sum":
                result = sum(values)
            else:
                result = sum(values) / len(values)
        else:
            arguments = [
                outputs[int(value[1:])] if re.fullmatch(r"#\d+", value) else _finqa_number(value)
                for value in raw_arguments
            ]
            left, right = arguments
            if operation == "add":
                result = left + right
            elif operation == "subtract":
                result = left - right
            elif operation == "multiply":
                result = left * right
            elif operation == "divide":
                result = left / right
            elif operation == "exp":
                result = left**right
            else:
                result = "yes" if left > right else "no"
        outputs.append(result)
    if not outputs:
        raise ValueError("FinQA program has no operations")
    result = outputs[-1]
    return round(result, 5) if isinstance(result, float) else result


def _split_top_level(program: str) -> list[str]:
    chunks = []
    start = 0
    depth = 0
    for index, character in enumerate(program):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("FinQA program has unbalanced parentheses")
        elif character == "," and depth == 0:
            chunks.append(program[start:index].strip())
            start = index + 1
    if depth != 0:
        raise ValueError("FinQA program has unbalanced parentheses")
    tail = program[start:].strip()
    if tail:
        chunks.append(tail)
    return chunks


def _finqa_number(value: Any) -> float:
    text = str(value).replace(",", "").replace("$", "").strip()
    text = text.split("(", maxsplit=1)[0].strip()
    if text.startswith("const_"):
        text = text[6:].replace("m1", "-1")
    if text.endswith("%"):
        return float(text[:-1]) / 100.0
    return float(text)


def _execution_matches(actual: Any, expected: Any) -> bool:
    if isinstance(actual, str) or isinstance(expected, str) and not _is_number(expected):
        return str(actual).strip().casefold() == str(expected).strip().casefold()
    try:
        return math.isclose(float(actual), float(expected), rel_tol=1e-5, abs_tol=1e-5)
    except (TypeError, ValueError):
        return False


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _operation_text(operation: str, arguments: list[str], result: str) -> str:
    left, right = arguments
    symbols = {
        "add": "+",
        "subtract": "-",
        "multiply": "*",
        "divide": "/",
        "exp": "^",
        "greater": ">",
    }
    if operation in symbols:
        return f"{left} {symbols[operation]} {right} = {result}."
    return f"{operation}({left}) = {result}."


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()

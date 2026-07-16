import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.datasets.formatting import (
    entailmentbank_gold_predicates,
    entailmentbank_reasoning_steps,
    format_entailmentbank_question,
    format_meqa_question,
    format_pfolio_question,
    format_prontoqa_question,
    format_proofwriter_question,
    parse_proofwriter_translation,
    prontoqa_reasoning_steps,
    pfolio_gold_predicates,
    meqa_gold_predicates,
    proofwriter_reasoning_steps,
)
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


def build_proofwriter(raw_dir: Path, output: Path) -> int:
    rows = []
    for path in sorted(raw_dir.glob("data-*.jsonl")):
        split = path.stem.replace("data-", "")
        for raw in _read_jsonl(path):
            parsed = parse_proofwriter_translation(raw)
            rows.append(
                {
                    "id": f"proofwriter_{split}_{len(rows) + 1:06d}",
                    "dataset": "proofwriter",
                    "question": format_proofwriter_question(parsed["context"], parsed["question"]),
                    "choices": ["True", "False"],
                    "gold_answer": _normalize_proofwriter_answer(parsed["answer"]),
                    "gold_reasoning": proofwriter_reasoning_steps(parsed),
                    "gold_predicates": [],
                    "metadata": {
                        "source_dataset": "proofwriter",
                        "source_file": str(path.relative_to(output.parents[1])),
                        "split": split,
                        "facts": _sentences_to_dict(parsed["context"]),
                        "raw": raw,
                    },
                }
            )
    write_jsonl(output, rows)
    return len(rows)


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


def build_pfolio(raw_dir: Path, output: Path) -> int:
    """Normalize the official P-FOLIO proof collection CSV without an LLM."""
    sources = sorted(raw_dir.glob("*.csv"))
    if not sources:
        raise FileNotFoundError(f"No P-FOLIO CSV found in {raw_dir}")
    source = sources[0]
    with source.open(encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))

    rows = []
    active_premises = ""
    active_story_id = "unknown"
    anchors = [index for index, row in enumerate(source_rows) if _pfolio_conclusion(row)]
    for anchor_position, start in enumerate(anchors):
        row = source_rows[start]
        raw_premises = _pfolio_premises(row)
        if raw_premises:
            active_premises = raw_premises
        story_id = str(row.get("story_id") or "").strip()
        if story_id:
            active_story_id = story_id
        premises_text = active_premises
        conclusion = _pfolio_conclusion(row)
        label = _pfolio_label(row.get("Truth Value", ""))
        if not premises_text or not conclusion or label is None:
            continue
        end = anchors[anchor_position + 1] if anchor_position + 1 < len(anchors) else len(source_rows)
        derivations = _pfolio_derivations(source_rows[start + 1 : end])
        premise_list = _pfolio_premise_list(premises_text)
        gold_predicates = pfolio_gold_predicates(premise_list, derivations)
        rows.append(
            {
                "id": f"pfolio_story_{active_story_id}_item_{anchor_position + 1:04d}",
                "dataset": "pfolio",
                "question": format_pfolio_question(premises_text, conclusion),
                "choices": ["True", "False", "Unknown"],
                "gold_answer": label,
                "gold_reasoning": [step["derivation"] for step in derivations],
                "gold_predicates": gold_predicates,
                "metadata": {
                    "source_dataset": "pfolio",
                    "source_file": str(source.relative_to(output.parents[1])),
                    "story_id": active_story_id,
                    "truth_value": str(row.get("Truth Value") or "").strip(),
                    "premises": premise_list,
                    "conclusion": conclusion,
                    "derivations": derivations,
                    "p_gold_source": "official_pfolio_human_proof",
                    "predicate_eval_eligible": label != "Unknown" and bool(gold_predicates),
                },
            }
        )
    write_jsonl(output, rows)
    return len(rows)


def _pfolio_premises(row: dict[str, str]) -> str:
    return str(row.get("Corrected Premises - NL") or row.get("Premises - NL") or "").strip()


def _pfolio_conclusion(row: dict[str, str]) -> str:
    return str(row.get("Corrected Conclusions - NL") or row.get("Conclusions - NL") or "").strip()


def _pfolio_label(value: Any) -> str | None:
    return {"T": "True", "F": "False", "U": "Unknown"}.get(str(value or "").strip().upper())


def _pfolio_premise_list(premises: str) -> list[str]:
    return [line.strip() for line in premises.splitlines() if line.strip()]


def _pfolio_derivations(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    derivations: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for row in rows:
        text = str(row.get("Derivation - Corrected") or row.get("Derivation") or "").strip()
        if not text:
            continue
        step_id = str(row.get("Derivation \nindex") or "").strip().upper()
        if not step_id or step_id in used_ids:
            step_id = f"D{len(derivations) + 1}"
            while step_id in used_ids:
                step_id = f"D{len(derivations) + 2}"
        used_ids.add(step_id)
        references = [part.strip() for part in str(row.get("Premises \nused") or "").replace(";", ",").split(",") if part.strip()]
        derivations.append(
            {
                "id": step_id,
                "premises_used": references,
                "derivation": text,
                "inference_rule": str(row.get("Inference rule") or "").strip(),
            }
        )
    return derivations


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
    parser.add_argument("--dataset", choices=["all", "entailmentbank", "proofwriter", "prontoqa", "pfolio", "meqa"], default="all")
    args = parser.parse_args()

    counts = {}
    if args.dataset in {"all", "entailmentbank"}:
        counts["entailmentbank"] = build_entailmentbank(Path("data/raw/entailmentbank_source"), Path("data/raw/entailmentbank.jsonl"))
    if args.dataset in {"all", "proofwriter"}:
        counts["proofwriter"] = build_proofwriter(Path("data/raw/proofwriter_source"), Path("data/raw/proofwriter.jsonl"))
    if args.dataset in {"all", "prontoqa"}:
        counts["prontoqa"] = build_prontoqa(Path("data/raw/prontoqa_source"), Path("data/raw/prontoqa.jsonl"))
    if args.dataset in {"all", "pfolio"}:
        counts["pfolio"] = build_pfolio(Path("data/raw/pfolio_source"), Path("data/raw/pfolio.jsonl"))
    if args.dataset in {"all", "meqa"}:
        counts["meqa"] = build_meqa(Path("data/raw/meqa_source"), Path("data/raw/meqa.jsonl"))

    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

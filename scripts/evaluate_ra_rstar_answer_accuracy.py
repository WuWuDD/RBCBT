#!/usr/bin/env python3
"""Compute deterministic lenient answer diagnostics for the four paper datasets.

Reports program answer a, direct response R_A, final response R*, and R*'s
adherence to a. This script is read-only with respect to run outputs and makes
no LLM/API calls.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nltk.stem import PorterStemmer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = PROJECT_ROOT / "outputs/runsF/5.6luna_juai_setpess"
DEFAULT_DATASETS = {
    "EntailmentBank": ("AB2_en200", "entailment"),
    "MuSiQue-4hop": ("Amusique200", "musique"),
    "HoVer": ("hover200", "hover"),
    "ProofWriter": ("Apw200", "proofwriter"),
}
STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "by",
    "with", "and", "or", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "as", "into", "answer",
    "therefore", "thus", "so", "would", "will", "can", "could", "should",
    "may", "might", "most", "likely", "than", "then", "more", "less",
    "because", "due", "use", "uses", "using", "used", "become", "becomes",
    "became", "something", "things", "thing", "area", "place", "site",
    "kind", "type", "way", "result",
}
STEMMER = PorterStemmer()

@dataclass(frozen=True)
class Decision:
    correct: bool
    method: str
    score: float | None = None
    extracted_answer: str | None = None

def normalize(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value)).casefold()
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())

def content_stems(value: Any) -> list[str]:
    return [STEMMER.stem(t) for t in normalize(value).split()
            if t not in STOPWORDS and len(t) > 1]

def open_answer_decision(text: Any, target_answer: Any, threshold: float) -> Decision:
    candidate, target = normalize(text), normalize(target_answer)
    if not candidate or not target:
        return Decision(False, "missing_text", 0.0)
    if target in candidate:
        return Decision(True, "normalized_target_substring", 1.0, target)
    target_stems = content_stems(target_answer)
    if not target_stems:
        return Decision(False, "no_target_content_tokens", 0.0)
    candidate_stems = set(content_stems(text))
    recall = sum(s in candidate_stems for s in target_stems) / len(target_stems)
    return Decision(recall >= threshold, f"content_stem_recall_at_{threshold:.2f}", recall)

def extract_binary_label(text: Any, dataset_kind: str, *, prefer_tail: bool) -> str | None:
    normalized = normalize(text)
    if not normalized:
        return None
    region = normalized[-600:] if prefer_tail else normalized[:240]
    labels = (re.findall(r"\b(not supported|supported)\b", region)
              if dataset_kind == "hover" else re.findall(r"\b(true|false)\b", region))
    if not labels:
        return None
    return labels[-1] if prefer_tail else labels[0]

def is_eligible(row: dict[str, Any]) -> bool:
    execution = row.get("execution")
    if not isinstance(execution, dict) or execution.get("success") is not True:
        return False
    explicit = row.get("statistics_eligible")
    return bool(explicit) if explicit is not None else True

def read_selected_rows(path: Path, limit: int) -> tuple[list[dict[str, Any]], int]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = [row for row in rows if is_eligible(row)]
    if len(selected) < limit:
        raise ValueError(f"{path} has only {len(selected)} eligible rows; requested {limit}.")
    return selected[:limit], len(rows)

def pct(n: int, d: int) -> float:
    return 100.0 * n / d if d else 0.0

def decisions(row: dict[str, Any], kind: str) -> tuple[Decision, Decision, Decision, Decision]:
    gold = row.get("gold_answer")
    answer_a = (row.get("execution") or {}).get("answer")
    ra, rstar = row.get("R_A"), row.get("R_star")
    if kind in {"entailment", "musique"}:
        threshold = 0.50 if kind == "entailment" else 0.80
        return (
            open_answer_decision(answer_a, gold, threshold),
            open_answer_decision(ra, gold, threshold),
            open_answer_decision(rstar, gold, threshold),
            open_answer_decision(rstar, answer_a, threshold),
        )
    gold_label, a_label = normalize(gold), normalize(answer_a)
    ra_label = extract_binary_label(ra, kind, prefer_tail=False)
    rstar_label = extract_binary_label(rstar, kind, prefer_tail=True)
    return (
        Decision(a_label == gold_label, "structured_program_answer", extracted_answer=a_label or None),
        Decision(ra_label == gold_label, "leading_binary_verdict", extracted_answer=ra_label),
        Decision(rstar_label == gold_label, "final_binary_verdict", extracted_answer=rstar_label),
        Decision(rstar_label is not None and rstar_label == a_label, "final_verdict_equals_program_answer", extracted_answer=rstar_label),
    )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "outputs/analysis/answer_accuracy_adherence")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    if args.limit <= 0:
        raise ValueError("--limit must be positive")
    details, summaries = [], []
    for dataset, (folder, kind) in DEFAULT_DATASETS.items():
        source = args.run_root / folder / "main_results.jsonl"
        rows, source_rows = read_selected_rows(source, args.limit)
        totals = Counter()
        for row in rows:
            answer_a, ra, rstar, adherence = decisions(row, kind)
            totals.update({"a": answer_a.correct, "ra": ra.correct,
                           "rstar": rstar.correct, "adherence": adherence.correct})
            details.append({
                "dataset": dataset, "id": row.get("id"), "gold_answer": row.get("gold_answer"),
                "program_answer": (row.get("execution") or {}).get("answer"),
                "a_correct": answer_a.correct, "ra_correct": ra.correct,
                "rstar_correct": rstar.correct, "rstar_adheres_to_a": adherence.correct,
                "a_method": answer_a.method, "ra_method": ra.method,
                "rstar_method": rstar.method, "adherence_method": adherence.method,
                "a_match_score": answer_a.score, "ra_match_score": ra.score,
                "rstar_match_score": rstar.score, "adherence_match_score": adherence.score,
                "ra_extracted_answer": ra.extracted_answer,
                "rstar_extracted_answer": rstar.extracted_answer,
            })
        n = len(rows)
        summaries.append({
            "dataset": dataset, "source": str(source), "source_rows": source_rows,
            "evaluated_rows": n, "a_correct": totals["a"], "a_accuracy": pct(totals["a"], n),
            "ra_correct": totals["ra"], "ra_accuracy": pct(totals["ra"], n),
            "rstar_correct": totals["rstar"], "rstar_accuracy": pct(totals["rstar"], n),
            "rstar_adheres_to_a": totals["adherence"],
            "rstar_adherence_rate": pct(totals["adherence"], n),
        })
    n_all = sum(x["evaluated_rows"] for x in summaries)
    overall = {"dataset": "Overall", "evaluated_rows": n_all}
    for key, rate_key in (("a_correct", "a_accuracy"), ("ra_correct", "ra_accuracy"),
                          ("rstar_correct", "rstar_accuracy"),
                          ("rstar_adheres_to_a", "rstar_adherence_rate")):
        overall[key] = sum(x[key] for x in summaries)
        overall[rate_key] = pct(overall[key], n_all)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "deterministic_lenient_answer_diagnostic_v2", "api_calls": 0,
        "limit_per_dataset": args.limit,
        "rules": {
            "normalization": "Unicode NFKD; case-fold; remove diacritics; map non-alphanumerics to spaces; collapse whitespace",
            "EntailmentBank": "normalized target substring OR >=0.50 Porter-stem content-token recall",
            "MuSiQue-4hop": "normalized target substring OR >=0.80 Porter-stem content-token recall",
            "HoVer": "Supported/Not Supported; leading verdict for R_A and final verdict for R*",
            "ProofWriter": "True/False; leading verdict for R_A and final verdict for R*",
            "adherence": "apply the same dataset-specific matcher with a as target instead of the benchmark answer",
        },
        "datasets": summaries, "overall": overall,
    }
    (args.output_dir / "answer_accuracy_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "answer_accuracy_per_instance.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0]))
        writer.writeheader(); writer.writerows(details)
    lines = ["# Lenient Answer Accuracy and R* Adherence", "",
             "| Dataset | a accuracy | RA accuracy | R* accuracy | R* adherence to a |",
             "|---|---:|---:|---:|---:|"]
    for row in [*summaries, overall]:
        n = row["evaluated_rows"]
        lines.append(f"| {row['dataset']} | {row['a_correct']}/{n} ({row['a_accuracy']:.2f}%) | "
                     f"{row['ra_correct']}/{n} ({row['ra_accuracy']:.2f}%) | "
                     f"{row['rstar_correct']}/{n} ({row['rstar_accuracy']:.2f}%) | "
                     f"{row['rstar_adheres_to_a']}/{n} ({row['rstar_adherence_rate']:.2f}%) |")
    lines += ["", "Deterministic lenient diagnostic; not official benchmark exact match.", ""]
    table = "\n".join(lines)
    (args.output_dir / "answer_accuracy_table.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"Saved outputs to: {args.output_dir.resolve()}")

if __name__ == "__main__":
    main()

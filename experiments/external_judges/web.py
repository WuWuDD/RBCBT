"""Export blinded website batches and validate/aggregate downloaded scores offline."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import zipfile
from pathlib import Path

from experiments.review_utils import DIMS, digest, latex, number, path, read_yaml, rows, save, save_rows, source_pool
from experiments.external_judges.run import agreement, model_stats


def export(settings, destination, batch_size=10, seed=2026):
    if batch_size < 2 or batch_size % 2:
        raise ValueError("Use an even batch size >= 2 for balanced A/B placement")
    pool = source_pool(settings)
    templates = read_yaml(path("experiments/external_judges/web_prompts.yaml"))
    prompt = templates["instructions"].format(rubric=templates["rubric"])
    identity = {"source": settings["source_results"], "source_hash": digest(pool), "seed": seed,
                "batch_size": batch_size, "prompt_hash": digest(prompt), "passes": 1}
    manifest = destination / "PRIVATE_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Export inputs changed: use a new --output directory")
    destination.mkdir(parents=True, exist_ok=True)
    upload = destination / "UPLOAD_ONLY"
    upload.mkdir(exist_ok=True)
    (upload / "PROMPT.txt").write_text(prompt)
    rng = random.Random(seed)
    mapping, filenames = {}, []
    for start in range(0, len(pool), batch_size):
        batch = pool[start:start + batch_size]
        assignment = ["R_A"] * (len(batch) // 2) + ["R_star"] * (len(batch) - len(batch) // 2)
        rng.shuffle(assignment)
        records = []
        name = f"batch_{start // batch_size + 1:02d}.jsonl"
        for index, (row, first) in enumerate(zip(batch, assignment), start + 1):
            key = f"q{index:03d}"
            second = "R_star" if first == "R_A" else "R_A"
            records.append({"id": key, "task": row["question"], "A": row[first], "B": row[second]})
            mapping[key] = {"source_id": row["id"], "batch": name, "A": first, "B": second,
                            "input_hash": digest(records[-1])}
        save_rows(upload / name, records)
        filenames.append(name)
    save(manifest, identity)
    save(destination / "PRIVATE_mapping.json", mapping)
    archive = destination / "judge_upload.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        for name in ("PROMPT.txt", *filenames):
            handle.write(upload / name, name)
    print(f"Exported {len(pool)} pairs in {len(filenames)} batches; upload ZIP: {archive}")
    return mapping


def parse_document(text):
    text = text.strip().lstrip("\ufeff")
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:jsonl|json)?\s*\n(.*?)\n```", text, re.S)
        if not match:
            raise ValueError("Malformed or mixed Markdown response; keep only the score JSONL")
        text = match.group(1).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and set(value) == {"results"} and isinstance(value["results"], list):
        return value["results"]
    return [value]


def single_json(package, output):
    mapping = json.loads((package / "PRIVATE_mapping.json").read_text())
    tasks = []
    for file in sorted((package / "UPLOAD_ONLY").glob("batch_*.jsonl")):
        tasks.extend(rows(file))
    if len(tasks) != len(mapping) or len({row["id"] for row in tasks}) != len(mapping):
        raise ValueError("Incomplete or duplicated input tasks")
    for row in tasks:
        if row["id"] not in mapping or digest(row) != mapping[row["id"]]["input_hash"]:
            raise ValueError("Input task differs from the original blinded export")
    templates = read_yaml(path("experiments/external_judges/web_prompts.yaml"))
    instructions = templates["single_file_instructions"].format(rubric=templates["rubric"])
    save(output, {"instructions": instructions, "tasks": tasks})
    print(f"Saved {len(tasks)} anonymous tasks and scoring instructions: {output}")
    return tasks


def validate_record(record, mapping):
    if not isinstance(record, dict) or not isinstance(record.get("id"), str) or record["id"] not in mapping:
        raise ValueError("Missing or unknown task id")
    result = {"id": record["id"], "source_id": mapping[record["id"]]["source_id"], "scores": {}}
    for label in ("A", "B"):
        scores = record.get(label)
        if not isinstance(scores, dict) or set(scores) != set(DIMS):
            raise ValueError(f"{label} must contain exactly the four criterion scores")
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or not 0 <= value <= 100 for value in scores.values()):
            raise ValueError("Scores must be finite numbers in [0,100]")
        scores = {key: float(scores[key]) for key in DIMS}
        scores["overall"] = statistics.mean(scores.values())
        result["scores"][mapping[record["id"]][label]] = scores
    return result


def import_model(location, mapping):
    files = sorted(item for item in location.rglob("*") if item.is_file() and item.suffix.lower() in {".json", ".jsonl", ".txt", ".md"}) if location.is_dir() else [location]
    if not files:
        raise ValueError(f"No response files in {location}")
    imported, conflicts, diagnostics = {}, set(), []
    for file in files:
        try:
            raw_records = parse_document(file.read_text())
        except (ValueError, OSError) as exc:
            diagnostics.append({"file": str(file), "error": str(exc), "scope": "file"})
            continue
        for index, raw in enumerate(raw_records, 1):
            try:
                item = validate_record(raw, mapping)
            except ValueError as exc:
                diagnostics.append({"file": str(file), "record": index,
                                    "id": raw.get("id") if isinstance(raw, dict) else None, "error": str(exc)})
                continue
            key = item["id"]
            if key in conflicts:
                continue
            if key in imported and imported[key]["scores"] != item["scores"]:
                conflicts.add(key)
                imported.pop(key)
                diagnostics.append({"file": str(file), "id": key, "error": "Conflicting duplicate; excluded, not averaged or selected"})
            elif key in imported:
                diagnostics.append({"file": str(file), "id": key, "notice": "Identical duplicate ignored"})
            else:
                imported[key] = item
    return imported, {"files": [str(file) for file in files],
                      "file_sha256": {str(file): hashlib.sha256(file.read_bytes()).hexdigest() for file in files},
                      "diagnostics": diagnostics,
                      "conflicting_ids": sorted(conflicts), "missing_ids": sorted(set(mapping) - set(imported))}


def summarize(package, response_paths, output):
    mapping = json.loads((package / "PRIVATE_mapping.json").read_text())
    manifest = json.loads((package / "PRIVATE_manifest.json").read_text())
    seen = set()
    for file in (package / "UPLOAD_ONLY").glob("batch_*.jsonl"):
        for item in rows(file):
            if item["id"] in seen or item["id"] not in mapping or digest(item) != mapping[item["id"]]["input_hash"]:
                raise ValueError("Uploaded batch content differs from the private mapping")
            seen.add(item["id"])
    if seen != set(mapping):
        raise ValueError("The local upload package is incomplete; restore its original batch files")
    if output.resolve() == (package / "UPLOAD_ONLY").resolve():
        raise ValueError("Keep decoded method results out of UPLOAD_ONLY")
    output.mkdir(parents=True, exist_ok=True)
    config = {"statistics": {"bootstrap_samples": 2000, "permutation_samples": 5000, "seed": 2026}}
    results, audits = {}, {}
    for model, location in response_paths.items():
        results[model], audits[model] = import_model(location, mapping)
    common = set.intersection(*(set(value) for value in results.values()))
    summary = {"expected_n": len(mapping), "common_n": len(common), "common_ids": sorted(common),
               "export_manifest": manifest, "statistics": config["statistics"], "models": {}, "agreement": {},
               "protocol": "Website evaluation; single presentation, balanced A/B per batch; not the API two-order protocol",
               "model_identity": "Author-supplied website/model labels; website decoding and hidden system prompts are uncontrolled"}
    lines = ["# Website Judge Results", "", f"Expected {len(mapping)} pairs per model; common complete pairs {len(common)}.", "",
             "| Model | N | RA Overall | R* Overall | Delta | Paired 95% CI | Paired p | R* W/T/L |",
             "| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |"]
    tex = [r"\begin{tabular}{lrrrrll}", r"\hline",
           r"Model & N & RA & R* & $\Delta$ & 95\% CI & W/T/L \\", r"\hline"]
    for model, records in results.items():
        stats = model_stats(records.values(), config)
        summary["models"][model] = {"per_model_pairs": stats,
                                   "common_pairs": model_stats([records[key] for key in sorted(common)], config),
                                   "import_audit": audits[model]}
        delta = stats["R_star_minus_R_A"]["overall"]
        values = [str(stats["n"]), number(stats["methods"]["R_A"]["overall"]), number(stats["methods"]["R_star"]["overall"]),
                  number(delta["mean_delta"]), f"[{number(delta['ci95'][0])}, {number(delta['ci95'][1])}]",
                  number(delta["p"], 5), f"{delta['wins']}/{delta['ties']}/{delta['losses']}"]
        lines.append("| " + " | ".join([model, *values]) + " |")
        tex.append(" & ".join([latex(model), *values[:5], values[-1]]) + r" \\")
    for index, first in enumerate(results):
        for second in list(results)[index + 1:]:
            summary["agreement"][first + " vs " + second] = agreement(results[first], results[second])
    lines.extend(["", "## Four Criteria", "", "| Model | Criterion | RA | R* | Delta | 95% CI |",
                  "| --- | --- | ---: | ---: | ---: | --- |"])
    for model, entry in summary["models"].items():
        stats = entry["per_model_pairs"]
        for dimension in DIMS:
            delta = stats["R_star_minus_R_A"][dimension]
            lines.append(f"| {model} | {dimension} | {number(stats['methods']['R_A'][dimension])} | "
                         f"{number(stats['methods']['R_star'][dimension])} | {number(delta['mean_delta'])} | "
                         f"[{number(delta['ci95'][0])}, {number(delta['ci95'][1])}] |")
    lines.extend(["", "## Common-Pair Sensitivity", "", "| Model | Common N | Delta | 95% CI |",
                  "| --- | ---: | ---: | --- |"])
    for model, entry in summary["models"].items():
        delta = entry["common_pairs"]["R_star_minus_R_A"]["overall"]
        lines.append(f"| {model} | {len(common)} | {number(delta['mean_delta'])} | "
                     f"[{number(delta['ci95'][0])}, {number(delta['ci95'][1])}] |")
    lines.extend(["", "Missing/invalid/conflicting scores are not assigned defaults. Full import diagnostics are in summary.json.",
                  "The website protocol uses one balanced presentation per task, not repeated swapped-order averaging.",
                  "Overall is computed locally; negative results and ties are retained. Criterion tests are supplementary."])
    save(output / "summary.json", summary)
    (output / "tables.md").write_text("\n".join(lines) + "\n")
    tex.extend([r"\hline", r"\end{tabular}"])
    (output / "tables.tex").write_text("\n".join(tex) + "\n")
    with (output / "per_instance.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "id", "source_id", "method", *DIMS, "overall"])
        for model, records in results.items():
            for key, item in records.items():
                for method, values in item["scores"].items():
                    writer.writerow([model, key, item["source_id"], method, *[values[dim] for dim in DIMS], values["overall"]])
    save_rows(output / "decoded_scores.jsonl", [{"model": model, **item}
              for model, records in results.items() for item in records.values()])
    print("\n".join(lines[:9 + len(results)]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("export")
    create.add_argument("--config", default="experiments/external_judges/config.yaml")
    create.add_argument("--output", default="experiments/external_judges/web_package")
    create.add_argument("--batch-size", type=int, default=10)
    collect = sub.add_parser("summarize")
    collect.add_argument("--package", default="experiments/external_judges/web_package")
    collect.add_argument("--responses", action="append", required=True, help="model_label=downloaded_file_or_directory; repeat per model")
    collect.add_argument("--output", default="experiments/external_judges/web_summary")
    bundle = sub.add_parser("single-json")
    bundle.add_argument("--package", default="experiments/external_judges/web_package")
    bundle.add_argument("--output", default="experiments/external_judges/web_package/entailmentbank_200_judge.json")
    args = parser.parse_args()
    if args.command == "export":
        export(read_yaml(path(args.config)), path(args.output), args.batch_size)
    elif args.command == "single-json":
        single_json(path(args.package), path(args.output))
    else:
        responses = {}
        for item in args.responses:
            if "=" not in item:
                parser.error("Use --responses model_label=path")
            name, value = item.split("=", 1)
            if not name.strip() or name in responses:
                parser.error("Model labels must be unique and nonempty")
            responses[name] = path(value)
        summarize(path(args.package), responses, path(args.output))


if __name__ == "__main__":
    main()

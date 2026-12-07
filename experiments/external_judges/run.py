"""Judge existing EntailmentBank RA/R* pairs with independent model endpoints."""

import argparse
import csv
import json
import logging
import math
import random
import statistics
import time
from itertools import combinations
from pathlib import Path

from experiments.review_utils import (
    DIMS, MeasuredClient, append, digest, freeze, implementation_files, number, paired,
    latex, path, read_yaml, rows, run_folder, run_lock, safe_error, save, save_rows, source_pool, usage,
)
from src.evaluation.explanation_length import word_count

LOG = logging.getLogger(__name__)
METHODS = ("R_A", "R_star")


def orders(row_id, seed, blocks):
    result = []
    for block in range(blocks):
        order = list(METHODS)
        random.Random(digest([seed, row_id, block])).shuffle(order)
        result.extend([order, list(reversed(order))])
    return result


def parse_scores(text, mapping):
    payload = json.loads(text)
    scores = payload.get("scores") if isinstance(payload, dict) else None
    if not isinstance(scores, dict) or set(scores) != set(mapping):
        raise ValueError("Expected scores for exactly the two anonymous labels")
    result = {}
    for anonymous, method in mapping.items():
        entry = scores[anonymous]
        if not isinstance(entry, dict) or any(dimension not in entry for dimension in DIMS):
            raise ValueError(f"Missing dimensions for {anonymous}")
        values = {dimension: entry[dimension] for dimension in DIMS}
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or not 0 <= value <= 100 for value in values.values()):
            raise ValueError("Scores must be finite numbers between 0 and 100")
        values["overall"] = statistics.mean(values.values())
        result[method] = values
    return result


def prepare(settings, folder):
    source = [{key: row.get(key) for key in ("id", "dataset", "question", "R_A", "R_star")}
              for row in source_pool(settings)]
    template_file = path(settings["prompts"])
    template = read_yaml(template_file)["llm_judge"]
    template.format(question="TASK", explanations="[Explanation 1]\nTEXT\n[Explanation 2]\nTEXT")
    if not isinstance(settings["repeat_blocks"], int) or isinstance(settings["repeat_blocks"], bool) or settings["repeat_blocks"] < 1:
        raise ValueError("repeat_blocks must be an integer >= 1")
    if int(settings["parse_retries"]) < 0:
        raise ValueError("parse_retries must be >= 0")
    if any(int(settings["statistics"][key]) < 1 for key in ("bootstrap_samples", "permutation_samples")):
        raise ValueError("Statistical repetition counts must be positive")
    freeze(folder, settings, source, [path(settings["source_results"]), template_file,
                                      *implementation_files(__file__)])
    if not (folder / "prompts_snapshot.yaml").exists():
        (folder / "prompts_snapshot.yaml").write_text(template_file.read_text())
    return source


def judge(settings, folder, source, names, client_factory=MeasuredClient):
    template = read_yaml(folder / "prompts_snapshot.yaml")["llm_judge"]
    for name in names:
        config = settings["judges"][name]
        if not config.get("model") or not config.get("base_url"):
            raise ValueError(f"Fill model and base_url for judges.{name}; no API request was sent for this judge")
    # Validate every selected credential before charging any selected judge.
    clients = {name: client_factory(settings["judges"][name], folder / name) for name in names}
    order_ids = [row["id"] for row in rows(folder / "source_snapshot.jsonl")] or [row["id"] for row in source]
    for name, client in clients.items():
        subfolder = folder / name
        file = subfolder / "judgments.jsonl"
        saved = {row["id"]: row for row in rows(file)}
        for index, original in enumerate(source, 1):
            state = saved.get(original["id"]) or {"id": original["id"], "passes": []}
            if state.get("status") == "complete":
                LOG.info("%s %d/%d reused: %s", name, index, len(source), original["id"])
                continue
            expected = orders(original["id"], settings["order_seed"], settings["repeat_blocks"])
            started = time.perf_counter()
            try:
                for pass_index in range(len(state["passes"]), len(expected)):
                    mapping = {f"Explanation {index}": method for index, method in enumerate(expected[pass_index], 1)}
                    blocks = "\n\n".join(f"[{anonymous}]\n{original[method]}" for anonymous, method in mapping.items())
                    prompt = template.format(question=original["question"], explanations=blocks)
                    client.set_request_context(instance_id=original["id"], judge=name,
                                               pass_index=pass_index, stage="explanation_judge")
                    assessed = None
                    for attempt in range(int(settings["parse_retries"]) + 1):
                        raw = client.generate(prompt, temperature=float(settings["judges"][name].get("temperature", 0)))
                        try:
                            assessed = parse_scores(raw, mapping)
                            break
                        except (ValueError, TypeError) as exc:
                            append(subfolder / "validation_failures.jsonl", {"id": original["id"],
                                   "pass_index": pass_index, "attempt": attempt + 1, "error": str(exc),
                                   "raw_response": raw})
                            if attempt == int(settings["parse_retries"]):
                                raise
                    state["passes"].append({"pass_index": pass_index, "mapping": mapping,
                                            "prompt": prompt, "raw_response": raw, "scores": assessed})
                    state["status"] = "in_progress"
                    saved[original["id"]] = state
                    save_rows(file, [saved[key] for key in order_ids if key in saved])
                state["scores"] = {method: {dimension: statistics.mean(
                    item["scores"][method][dimension] for item in state["passes"])
                    for dimension in (*DIMS, "overall")} for method in METHODS}
                state.update(status="complete", word_counts={method: word_count(original[method]) for method in METHODS})
                state.pop("error", None)
            except Exception as exc:
                state.update(status="failed", error=safe_error(exc, getattr(client, "api_key", None)))
                LOG.exception("Judge failed: %s %s", name, original["id"])
            state["latest_attempt_seconds"] = time.perf_counter() - started
            saved[original["id"]] = state
            save_rows(file, [saved[key] for key in order_ids if key in saved])
            LOG.info("%s %d/%d %s: %s", name, index, len(source), state["status"], original["id"])
            if hasattr(client, "events"):
                client.events.clear()


def model_stats(records, settings):
    records = list(records)
    result = {"n": len(records), "methods": {}, "R_star_minus_R_A": {}}
    for method in METHODS:
        result["methods"][method] = {dimension: statistics.mean(row["scores"][method][dimension] for row in records)
                                     if records else None for dimension in (*DIMS, "overall")}
    for dimension in (*DIMS, "overall"):
        result["R_star_minus_R_A"][dimension] = paired([
            row["scores"]["R_star"][dimension] - row["scores"]["R_A"][dimension] for row in records], settings["statistics"])
    return result


def agreement(a, b):
    common = sorted(set(a) & set(b))
    da = [a[key]["scores"]["R_star"]["overall"] - a[key]["scores"]["R_A"]["overall"] for key in common]
    db = [b[key]["scores"]["R_star"]["overall"] - b[key]["scores"]["R_A"]["overall"] for key in common]
    sign = lambda value: 0 if abs(value) <= 1e-9 else (1 if value > 0 else -1)
    matches = sum(sign(x) == sign(y) for x, y in zip(da, db))
    correlation = None
    if len(common) >= 2 and statistics.pstdev(da) > 0 and statistics.pstdev(db) > 0:
        ma, mb = statistics.mean(da), statistics.mean(db)
        correlation = sum((x-ma)*(y-mb) for x, y in zip(da, db)) / math.sqrt(
            sum((x-ma)**2 for x in da) * sum((y-mb)**2 for y in db))
    return {"n": len(common), "score_delta_direction_agreement": matches / len(common) if common else None,
            "delta_pearson_correlation": correlation,
            "note": "Direction is computed from score deltas; it is not a human preference judgment"}


def summarize(settings, folder, source, names):
    identifiers = {row["id"] for row in source}
    all_records = {name: {row["id"]: row for row in rows(folder / name / "judgments.jsonl")
                          if row["id"] in identifiers} for name in names}
    complete = {name: {key: row for key, row in records.items() if row.get("status") == "complete"}
                for name, records in all_records.items()}
    common = set.intersection(*(set(records) for records in complete.values())) if complete else set()
    summary = {"requested_n": len(source), "judges": {}, "common_n": len(common),
               "common_ids": [row["id"] for row in source if row["id"] in common],
               "agreement": {}, "rubric_scale": "0-100; Overall computed externally",
               "protocol": {"generation_rerun": False, "gold_annotations_in_prompt": False,
                            "methods_visible": False, "paired_orders_per_block": 2,
                            "repeat_blocks": settings["repeat_blocks"], "order_seed": settings["order_seed"],
                            "local_response_cache": False, "fallback_scores": False,
                            "declared_model_identity": "API routing aliases, not independently verified backend identities"}}
    lines = ["# Independent Judges: Existing EntailmentBank RA vs R*", "",
             f"Requested pairs: {len(source)}. Common complete pairs across selected judges: {len(common)}.", "",
             "## Per-Judge Complete Pairs", "",
             "| Judge | Model | N | RA Overall | R* Overall | Delta | Paired 95% CI | Paired p | R* W/T/L |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |"]
    for name in names:
        records = complete[name]
        primary = model_stats(records.values(), settings)
        common_result = model_stats([records[key] for key in sorted(common)], settings)
        events = [event for event in rows(folder / name / "api_events.jsonl") if event.get("instance_id") in identifiers]
        position_deltas = []
        for row in records.values():
            first, second = [], []
            for item in row["passes"]:
                delta = item["scores"]["R_star"]["overall"] - item["scores"]["R_A"]["overall"]
                (first if item["mapping"]["Explanation 1"] == "R_star" else second).append(delta)
            position_deltas.append(statistics.mean(first) - statistics.mean(second))
        summary["judges"][name] = {"model": settings["judges"][name]["model"], "per_judge_pairs": primary,
                                   "common_pairs": common_result, "usage_all_attempts": usage(events),
                                   "order_effect_delta_mean": statistics.mean(position_deltas) if position_deltas else None,
                                   "failed": [{"id": key, "error": row.get("error")} for key, row in all_records[name].items()
                                              if row.get("status") == "failed"],
                                   "pending_ids": [row["id"] for row in source if row["id"] not in records]}
        delta = primary["R_star_minus_R_A"]["overall"]
        lines.append(f"| {name} | {settings['judges'][name]['model']} | {primary['n']} | "
                     f"{number(primary['methods']['R_A']['overall'])} | {number(primary['methods']['R_star']['overall'])} | "
                     f"{number(delta['mean_delta'])} | [{number(delta['ci95'][0])}, {number(delta['ci95'][1])}] | "
                     f"{number(delta['p'], 5)} | {delta['wins']}/{delta['ties']}/{delta['losses']} |")
    for a, b in combinations(names, 2):
        summary["agreement"][a + " vs " + b] = agreement(complete[a], complete[b])
    lines.extend(["", "## Criterion-Level Paired Differences", "",
                  "| Judge | Criterion | N | RA | R* | Delta | 95% CI | Paired p |",
                  "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |"])
    for name, entry in summary["judges"].items():
        for dimension in DIMS:
            stats = entry["per_judge_pairs"]
            delta = stats["R_star_minus_R_A"][dimension]
            lines.append(f"| {name} | {dimension} | {stats['n']} | {number(stats['methods']['R_A'][dimension])} | "
                         f"{number(stats['methods']['R_star'][dimension])} | {number(delta['mean_delta'])} | "
                         f"[{number(delta['ci95'][0])}, {number(delta['ci95'][1])}] | {number(delta['p'], 5)} |")
    lines.extend(["", "## Common-Pair Sensitivity and Order Effects", "",
                  "| Judge | Common N | Common delta | 95% CI | R*-first minus R*-second delta |",
                  "| --- | ---: | ---: | --- | ---: |"])
    for name, entry in summary["judges"].items():
        delta = entry["common_pairs"]["R_star_minus_R_A"]["overall"]
        lines.append(f"| {name} | {len(common)} | {number(delta['mean_delta'])} | "
                     f"[{number(delta['ci95'][0])}, {number(delta['ci95'][1])}] | {number(entry['order_effect_delta_mean'])} |")
    lines.extend(["", "## Judge Agreement", "", "| Judges | Shared N | Delta-direction agreement | Delta correlation |",
                  "| --- | ---: | ---: | ---: |"])
    for label, value in summary["agreement"].items():
        rate = value["score_delta_direction_agreement"]
        lines.append(f"| {label} | {value['n']} | {number(100*rate if rate is not None else None)}% | "
                     f"{number(value['delta_pearson_correlation'], 3)} |")
    lines.extend(["", "## Evaluation Usage and Completion", "",
                  "| Judge | Complete | Failed | Pending/incomplete | Input tokens | Output tokens | Total tokens | Truncated responses |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name, entry in summary["judges"].items():
        counts = entry["usage_all_attempts"]
        lines.append(f"| {name} | {entry['per_judge_pairs']['n']} | {len(entry['failed'])} | {len(entry['pending_ids'])} | "
                     f"{number(counts['prompt_tokens'], 0)} | {number(counts['completion_tokens'], 0)} | "
                     f"{number(counts['total_tokens'], 0)} | {counts['truncated_responses']} |")
    lines.extend(["", "Means are paired within each judge. Use common-pair results to compare judges when completion sets differ.",
                  "W/T/L is computed from score differences, not a model-generated winner or human preference.",
                  "Overall is the primary endpoint; per-dimension p-values are unadjusted supplementary analyses.",
                  "Transport aliases do not authenticate the relay's backend model identity. Negative results are retained.",
                  "Raw outputs, anonymous mappings, failures, usage, and source text are saved; no score defaults are used."])
    save(folder / "summary.json", summary)
    (folder / "tables.md").write_text("\n".join(lines) + "\n")
    tex = [r"% Per-judge paired cohorts; CI is paired bootstrap; W/T/L is R* vs RA.",
           r"\begin{tabular}{lrrrrll}", r"\hline",
           r"Judge & N & RA & R* & $\Delta$ & 95\% CI & W/T/L \\", r"\hline"]
    for name, entry in summary["judges"].items():
        stats = entry["per_judge_pairs"]
        delta = stats["R_star_minus_R_A"]["overall"]
        tex.append(" & ".join([latex(settings["judges"][name]["model"]), str(stats["n"]),
                   number(stats["methods"]["R_A"]["overall"]), number(stats["methods"]["R_star"]["overall"]),
                   number(delta["mean_delta"]), f"[{number(delta['ci95'][0])}, {number(delta['ci95'][1])}]",
                   f"{delta['wins']}/{delta['ties']}/{delta['losses']}"]) + r" \\")
    tex.extend([r"\hline", r"\end{tabular}"])
    (folder / "tables.tex").write_text("\n".join(tex) + "\n")
    with (folder / "per_instance.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        fields = [f"{method}_{dimension}" for method in METHODS for dimension in (*DIMS, "overall")]
        writer.writerow(["id", "judge", "status", *fields, "overall_delta", "RA_words", "Rstar_words"])
        for name, records in all_records.items():
            for row in source:
                record = records.get(row["id"], {})
                a = (record.get("scores", {}).get("R_A") or {}).get("overall")
                b = (record.get("scores", {}).get("R_star") or {}).get("overall")
                values = [(record.get("scores", {}).get(method) or {}).get(dimension)
                          for method in METHODS for dimension in (*DIMS, "overall")]
                writer.writerow([row["id"], name, record.get("status", "pending"), *values,
                                 b-a if a is not None and b is not None else None,
                                 word_count(row["R_A"]), word_count(row["R_star"])])
    print("\n".join(lines[:9 + len(names)]), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/external_judges/config.yaml")
    parser.add_argument("--run-name", default="entailmentbank_external_200")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--judges", help="Comma-separated config names; omit to run enabled judges")
    parser.add_argument("--stage", choices=("prepare", "judge", "summarize", "all"), default="all")
    args = parser.parse_args()
    settings = read_yaml(path(args.config))
    limit = args.limit if args.limit is not None else int(settings["limit"])
    if not 0 < limit <= int(settings["source_size"]):
        parser.error("--limit must be between 1 and source_size")
    names = args.judges.split(",") if args.judges else [name for name, value in settings["judges"].items() if value.get("enabled", True)]
    if not names or len(set(names)) != len(names) or any(name not in settings["judges"] for name in names):
        parser.error("Select unique valid names from judges in the config")
    folder = run_folder(settings, args.run_name)
    with run_lock(folder):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler(), logging.FileHandler(folder / "run.log")])
        source = prepare(settings, folder)[:limit]
        if args.stage in {"judge", "all"}:
            judge(settings, folder, source, names)
        if args.stage != "prepare":
            result = summarize(settings, folder, source, names)
            if args.stage in {"judge", "all"} and any(result["judges"][name]["per_judge_pairs"]["n"] != limit for name in names):
                raise SystemExit(1)
        LOG.info("Saved in %s", folder)


if __name__ == "__main__":
    main()

"""Auditable, offline weight sensitivity on stored best-of-K artifacts."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import yaml

from .core import (DIMENSIONS, aggregate, distribution, evaluate, grid_weights,
                   load_source, random_families, simulate, source_jaccard, weight_schemes, weights)
from .plots import make_plots
from .report import make_tables


ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve().parent
LOG = logging.getLogger("weight_sensitivity")


def resolve(value):
    file = Path(value)
    return file if file.is_absolute() else ROOT / file


def atomic_write(file, text):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=file.parent, encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(file)


def save(file, value):
    atomic_write(file, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def save_rows(file, values):
    atomic_write(file, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n" for row in values))


def save_csv(file, rows):
    rows = list(rows)
    if not rows:
        atomic_write(file, "")
        return
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                         for key, value in row.items()})
    atomic_write(file, buffer.getvalue())


def score_diagnostics(records):
    pool_rows, scores, candidate_pairs = [], [], []
    for record in records:
        baseline = record.final_scores[record.baseline_id]
        dominated_by_baseline = []
        for cid in record.selection_pool:
            current = record.final_scores[cid]
            if cid != record.baseline_id:
                dominated_by_baseline.append(all(baseline[d] >= current[d] for d in DIMENSIONS)
                                             and any(baseline[d] > current[d] for d in DIMENSIONS))
        pool_rows.append({"id": record.id, "pool_size": len(record.selection_pool),
                          "singleton_pool": len(record.selection_pool) == 1,
                          "baseline_dominates_all_other_pool_candidates": bool(dominated_by_baseline) and all(dominated_by_baseline)})
        for index, first in enumerate(record.selection_pool):
            for second in record.selection_pool[index+1:]:
                a, b = record.candidates[first], record.candidates[second]
                candidate_pairs.append({"id": record.id, "first_candidate": first, "second_candidate": second,
                    "source_jaccard": source_jaccard(a["selected_source_ids"], b["selected_source_ids"]),
                    "same_source_set": set(a["selected_source_ids"]) == set(b["selected_source_ids"]),
                    "predicate_count_difference": a["predicate_count"] - b["predicate_count"]})
        for cid in record.final_order:
            candidate = record.candidates[cid]
            scores.append({"id": record.id, "candidate_id": cid, "perspective": candidate["perspective"],
                           "in_saved_pool": cid in record.selection_pool,
                           "original_winner": cid == record.baseline_id,
                           "predicate_count": candidate["predicate_count"],
                           "selected_source_count": len(candidate["selected_source_ids"]),
                           **{key: record.final_scores[cid][key] for key in DIMENSIONS},
                           "saved_utility": record.final_scores[cid]["utility"]})
    summary = {"singleton_pool_n": sum(row["singleton_pool"] for row in pool_rows),
               "multi_candidate_pool_n": sum(not row["singleton_pool"] for row in pool_rows),
               "baseline_dominates_all_other_pool_candidates_n": sum(row["baseline_dominates_all_other_pool_candidates"] for row in pool_rows),
               "pool_pairwise_source_jaccard_macro": float(np.mean([
                   np.mean([p["source_jaccard"] for p in candidate_pairs if p["id"] == record.id])
                   for record in records if len(record.selection_pool) > 1])) if candidate_pairs else None,
               "same_source_set_fraction_across_candidate_pairs": float(np.mean([p["same_source_set"] for p in candidate_pairs])) if candidate_pairs else None,
               "criterion_score_diagnostics": {key: {
                   **distribution([row[key] for row in scores]),
                   "fraction_ge_95": float(np.mean([row[key] >= 95 for row in scores]))}
                   for key in DIMENSIONS},
               "interpretation": "Internal evaluator distributions only. Singleton pools and dominated alternatives can make apparent weight stability unsurprising."}
    return pool_rows, scores, candidate_pairs, summary


def analyze(records, settings, folder, audit):
    count = int(settings["statistics"]["bootstrap_samples"])
    seed = int(settings["statistics"]["seed"])
    if count < 1:
        raise ValueError("bootstrap_samples must be positive")
    draws = np.random.default_rng(seed).integers(0, len(records), size=(count, len(records)))
    schemes = weight_schemes(settings)
    all_rows, summaries, changed_cases = [], [], []
    LOG.info("Analyzing %s instances across %s predefined/interpolated weight settings", len(records), len(schemes))
    for index, scheme in enumerate(schemes, 1):
        evaluated = [evaluate(record, scheme["weights"]) for record in records]
        stat = aggregate(evaluated, draws)
        nontrivial = [row for row in evaluated if row["selection_pool_size"] > 1]
        stat["multi_candidate_pool_n"] = len(nontrivial)
        stat["winner_change_rate_within_multi_candidate_pools"] = float(np.mean([row["winner_changed"] for row in nontrivial])) if nontrivial else None
        summaries.append({**scheme, "summary": stat})
        for record, row in zip(records, evaluated):
            all_rows.append({"scheme": scheme["name"], "family": scheme["family"], "weights": scheme["weights"], **row})
            if scheme["family"] == "primary" and row["winner_changed"]:
                changed_cases.append({"scheme": scheme["name"], **row,
                    "baseline_predicates": record.candidates[record.baseline_id]["semantic_predicates"],
                    "selected_predicates": record.candidates[row["selected_candidate_id"]]["semantic_predicates"]})
        # Named settings exercise the scalar implementation; the batch engine must agree.
        fast, _ = simulate(records, [scheme["weights"]])
        for key in fast:
            expected = float(np.mean([row[key] for row in evaluated]))
            if not np.isclose(fast[key][0], expected, atol=1e-12, rtol=0):
                raise ValueError(f"Scalar/vectorized replay disagreement: {scheme['name']}/{key}")
        if index <= 4 or index % 10 == 0:
            LOG.info("Setting %s/%s %s: changed=%.1f%%, source Jaccard=%.3f", index, len(schemes), scheme["name"], 100*stat["winner_changed"]["mean"], stat["source_jaccard"]["mean"])
    save_rows(folder / "per_instance.jsonl", all_rows)
    save_csv(folder / "per_instance.csv", [{k: v for k, v in row.items() if k not in ("selected_criterion_scores",)} for row in all_rows])
    save_rows(folder / "changed_cases.jsonl", changed_cases)
    summary_csv = []
    for scheme in summaries:
        item = {"scheme": scheme["name"], "label": scheme["label"], "family": scheme["family"],
                **{f"weight_{key}": scheme["weights"][i] for i, key in enumerate(DIMENSIONS)}, "n": len(records)}
        for key, value in scheme["summary"].items():
            if isinstance(value, dict) and set(value) == {"mean", "ci95"}:
                item.update({key: value["mean"], key+"_ci_low": value["ci95"][0], key+"_ci_high": value["ci95"][1]})
        summary_csv.append(item)
    save_csv(folder / "profiles.csv", summary_csv)
    pool_rows, score_rows, candidate_pairs, pool_summary = score_diagnostics(records)
    save_csv(folder / "candidate_scores.csv", score_rows)
    save_csv(folder / "pool_diagnostics.csv", pool_rows)
    save_csv(folder / "candidate_pairwise_overlap.csv", candidate_pairs)
    random_summary, random_rows, instance_random = {}, [], []
    for name, matrix, description in random_families(settings, weights(settings["baseline_weights"])):
        LOG.info("Random stress test %s: %s weight draws", name, len(matrix))
        metrics, per_instance = simulate(records, matrix)
        random_summary[name] = {"draws": len(matrix), "sampling": description,
                                "distributions": {key: distribution(value) for key, value in metrics.items()}}
        for index, vector in enumerate(matrix):
            random_rows.append({"family": name, "draw": index,
                                **{f"weight_{key}": float(vector[i]) for i, key in enumerate(DIMENSIONS)},
                                **{key: float(value[index]) for key, value in metrics.items()}})
        instance_random.extend({"family": name, **row} for row in per_instance)
    save_csv(folder / "random_weights.csv", random_rows)
    save_rows(folder / "random_per_instance.jsonl", instance_random)
    grid = grid_weights(settings)
    grid_metrics, _ = simulate(records, [item["weights"] for item in grid])
    grid_rows = [{**item, **{key: float(value[index]) for key, value in grid_metrics.items()}}
                 for index, item in enumerate(grid)]
    save_csv(folder / "weight_grid.csv", grid_rows)
    # Pairwise source overlap for all main profiles; no human/gold matching is inferred.
    primary = {s["name"] for s in summaries if s["family"] == "primary"}
    indexed = {(row["scheme"], row["id"]): row for row in all_rows if row["scheme"] in primary}
    pairwise = []
    for first in sorted(primary):
        for second in sorted(primary):
            values = [source_jaccard(indexed[first, r.id]["selected_source_ids"], indexed[second, r.id]["selected_source_ids"]) for r in records]
            pairwise.append({"first": first, "second": second, **mean_ci_values(values, draws)})
    save_csv(folder / "profile_pairwise_overlap.csv", pairwise)
    summary = {"protocol": "fixed_candidate_pool_frozen_scores_saved_gate_v1", "n": len(records),
               "scope": "Offline final-selection and screening-input sensitivity. Not end-to-end regeneration, semantic gold alignment, or final explanation evaluation.",
               "baseline_weights": weights(settings["baseline_weights"]), "dimensions": DIMENSIONS,
               "statistics": {**settings["statistics"], "rng": "NumPy default_rng/PCG64",
                              "random_weight_seed": seed+1, "confidence_intervals": "percentile instance bootstrap; shared draws across named schemes", "hypothesis_tests": "none"},
               "input_audit": audit, "pool_diagnostics": pool_summary,
               "schemes": summaries, "random_sensitivity": random_summary,
               "grid_config": settings["grid"], "grid_points": len(grid),
               "quality_or_coverage_results": None, "api_calls": 0,
               "end_to_end_warning": "Weights can change ordered refinement inputs. The original refined candidate and evaluator scores stay frozen even then; do not interpret this analysis as a new full-pipeline run."}
    save(folder / "summary.json", summary)
    markdown, tex = make_tables(summary)
    atomic_write(folder / "tables.md", markdown)
    atomic_write(folder / "tables.tex", tex)
    primary = {s["name"]: s["summary"] for s in summaries if s["family"] == "primary"}
    alternatives = [primary[key] for key in ("uniform", "reasoning_first", "compression_first")]
    changes = [100*s["winner_changed"]["mean"] for s in alternatives]
    overlaps = [s["source_jaccard"]["mean"] for s in alternatives]
    refinement_changes = [100*s["screening_order_changed"]["mean"] for s in alternatives]
    paragraph = (
        "\\paragraph{Utility-Weight Sensitivity.}\n"
        f"We performed an offline, fixed-candidate-pool analysis on {len(records)} EntailmentBank instances, "
        "holding stored candidate sets, evaluator scores, and historical gate pools fixed. "
        "We compared the original coefficients with equal weights, reasoning-chain emphasis, and redundancy/conciseness emphasis. "
        f"These alternatives changed the selected candidate in {min(changes):.1f}--{max(changes):.1f}\\% of instances, "
        f"while mean provenance-ID Jaccard relative to the original selection ranged from {min(overlaps):.3f} to {max(overlaps):.3f}. "
        "Candidate-pool overlap is reported separately to contextualize this stability. "
        "We additionally examined one-factor perturbations, an interpolation trajectory, local random perturbations, and a global simplex stress test. "
        f"Ordered refinement inputs changed for {min(refinement_changes):.1f}--{max(refinement_changes):.1f}\\% of instances under the three main alternatives. "
        "Accordingly, these results characterize sensitivity within the recorded pool, not robustness of regenerated refinements or final explanation quality. "
        f"Named-setting intervals use {count} paired instance-bootstrap resamples with seed {seed}.\n")
    atomic_write(folder / "report_excerpt.tex", paragraph)
    make_plots(summary, grid_rows, folder / "figures")
    LOG.info("Saved summary, tables, 4 editable SVG figures, per-instance decisions and all weight draws")
    return summary


def mean_ci_values(values, draws):
    from .core import mean_ci
    value = mean_ci(values, draws)
    return {"source_jaccard": value["mean"], "ci_low": value["ci95"][0], "ci_high": value["ci95"][1]}


def build_bundle(folder):
    reproduction = folder / "reproduction"
    reproduction.mkdir(exist_ok=True)
    for file in MODULE.glob("*"):
        if file.is_file() and file.suffix in (".py", ".md", ".yaml", ".sh", ".txt"):
            shutil.copy2(file, reproduction / file.name)
    destination = folder.parent / f"{folder.name}_bundle.zip"
    temporary = destination.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(folder.rglob("*")):
            if file.is_file() and file.name != ".lock":
                archive.write(file, file.relative_to(folder.parent))
    temporary.replace(destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/weight_sensitivity/config.yaml")
    parser.add_argument("--source")
    parser.add_argument("--run-name", default="en200_weights")
    parser.add_argument("--limit", type=int, help="Debug prefix only; default uses the entire declared cohort")
    parser.add_argument("--stage", choices=("audit", "all"), default="all")
    args = parser.parse_args(argv)
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("--run-name must be a single directory name")
    config_file = resolve(args.config)
    settings = yaml.safe_load(config_file.read_text())
    if args.source:
        settings["source_results"] = args.source
    baseline = weights(settings["baseline_weights"])
    source = resolve(settings["source_results"])
    folder = resolve(settings["output_root"]) / args.run_name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another analysis is using {folder}") from None
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler(), logging.FileHandler(folder / "run.log")], force=True)
        records, audit = load_source(source, baseline, int(settings["expected_n"]), args.limit)
        files = [*sorted(MODULE.glob("*.py")), config_file]
        manifest = {"settings": settings, "limit": args.limit,
                    "source_file_sha256": audit["source_file_sha256"],
                    "file_hashes": {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    "scope": "offline frozen candidate pool; no models called"}
        manifest_file = folder / "manifest.json"
        if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
            raise ValueError("Source, settings, or implementation changed. Use a new --run-name; existing results were not overwritten.")
        save(folder / "input_audit.json", audit)
        if audit["status"] != "passed":
            raise ValueError(f"Input audit failed; see {folder / 'input_audit.json'}. No eligible failures are silently dropped.")
        save(manifest_file, manifest)
        save(folder / "environment.json", {"python": sys.version, "platform": platform.platform(),
             "numpy": np.__version__, "pyyaml": yaml.__version__, "api_calls": 0})
        save_rows(folder / "source_snapshot.jsonl", [record.snapshot() for record in records])
        atomic_write(folder / "config_snapshot.yaml", yaml.safe_dump(settings, sort_keys=False))
        LOG.info("Input audit passed; %s/%s eligible baseline selections and refinement inputs reproduced", audit["valid_eligible_records"], audit["expected_n"])
        if args.stage == "audit":
            LOG.info("Audit only; no sensitivity results generated. Run --stage all with the same name to continue.")
            return folder
        summary = analyze(records, settings, folder, audit)
        for item in summary["schemes"]:
            if item["family"] == "primary":
                stat = item["summary"]
                LOG.info("%s: changed=%.2f%%, source Jaccard=%.4f, Pess=%.2f, Size/raw=%.2f%%, changed refinement inputs=%.2f%%",
                         item["label"], 100*stat["winner_changed"]["mean"], stat["source_jaccard"]["mean"],
                         stat["predicate_count"]["mean"], 100*stat["size_ratio_full_raw"]["mean"], 100*stat["screening_order_changed"]["mean"])
        bundle = build_bundle(folder)
        LOG.info("Complete. Results: %s; evidence bundle: %s", folder, bundle)
    return folder


if __name__ == "__main__":
    main()

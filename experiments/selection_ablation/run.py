"""Three-arm selection ablation using frozen upstream artifacts and fresh plan/write."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import time
from pathlib import Path
from statistics import mean

from experiments import review_utils as shared
from experiments.candidate_controls.usage import UsageClient
from experiments.planned_no_predicates.run import parse_scores
from experiments.selection_ablation.core import METHODS, generation_inputs, load_source
from src.explanations.backtranslator import BackTranslator
from src.llm.prompts import PromptLibrary
from src.predicates.predicate import Predicate
from src.utils.io import read_yaml


HERE = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)


class StudyClient(UsageClient):
    """Shared endpoint-aware cache plus complete request/response and timing logs."""

    def __init__(self, settings, folder):
        cfg = dict(settings["llm"])
        key_env = cfg.pop("api_key_env", "OPENAI_API_KEY")
        key = os.getenv(key_env)
        if not key:
            raise ValueError(f"Missing environment variable {key_env}")
        cfg.pop("temperature")
        cfg["default_max_tokens"] = cfg.pop("max_tokens")
        cfg["cache_dir"] = shared.path(cfg["cache_dir"])
        super().__init__(**cfg, api_key=key, mock=False, usage_path=folder / "usage.jsonl",
                         saturation_log_path=folder / "token_saturation.jsonl")
        self.folder = folder

    def generate(self, prompt, temperature=0.0, max_tokens=None):
        start = time.perf_counter()
        record = {**self.request_context, "prompt": prompt, "model": self.model,
                  "base_url": self.base_url, "temperature": temperature,
                  "max_tokens": self.default_max_tokens if max_tokens is None else max_tokens}
        try:
            response = super().generate(prompt, temperature, max_tokens)
            record.update(status="complete", response=response)
            return response
        except Exception as exc:
            record.update(status="failed", error=shared.safe_error(exc, self.api_key))
            raise
        finally:
            record["seconds"] = time.perf_counter() - start
            shared.append(self.folder / "requests.jsonl", record)

    def _wait_before_retry(self, attempt, reason):
        self._write({**self.request_context, "kind": "transport_retry", "attempt": attempt + 1,
                     "reason": shared.safe_error(reason, self.api_key)})
        super()._wait_before_retry(attempt, reason)


def index(file):
    values = shared.rows(file)
    result = {value["id"]: value for value in values}
    if len(values) != len(result):
        raise ValueError(f"Duplicate IDs in {file}")
    return result


def persist(file, records):
    shared.save_rows(file, list(records.values()))


def prepare(settings, folder):
    source, selections, audit = load_source(settings)
    files = [*shared.implementation_files(__file__),
             HERE.parent / "candidate_controls" / "usage.py",
             HERE.parent / "candidate_controls" / "cache_store.py",
             HERE.parent / "planned_no_predicates" / "run.py",
             HERE.parent / "weight_sensitivity" / "core.py",
             shared.path(settings["prompts"]), shared.path(settings["source_results"])]
    upgrade_quality_only(settings, source, selections, files, folder)
    shared.freeze(folder, settings, source, files)
    shared.save(folder / "source_audit.json", audit)
    shared.save_rows(folder / "selected_sets.jsonl", [
        {"id": row["id"], "conditions": selections[row["id"]]} for row in source])
    frozen = folder / "prompts.yaml"
    if not frozen.exists():
        shutil.copyfile(shared.path(settings["prompts"]), frozen)
    return source, selections


def upgrade_quality_only(settings, source, selections, files, folder):
    """Migrate only the known coverage-to-quality reduction, preserving completed work."""
    import hashlib
    manifest_file = folder / "manifest.json"
    if not manifest_file.exists():
        return
    old = json.loads(manifest_file.read_text(encoding="utf-8"))
    old_settings = old.get("settings", {})
    if "source_coverage" not in old_settings or "source_coverage" in settings:
        return
    reduced = {k: v for k, v in old_settings.items() if k not in ("source_coverage", "gold_coverage")}
    if reduced != settings or old.get("source_hash") != shared.digest(source):
        raise ValueError("Generation/judge settings or source changed; use a new --run-name")
    frozen_prompts = folder / "prompts.yaml"
    current = PromptLibrary(shared.path(settings["prompts"])).templates
    previous = PromptLibrary(frozen_prompts).templates
    names = ("R_star_evidence_plan", "R_star_final", "llm_judge")
    if any(previous.get(name) != current.get(name) for name in names):
        raise ValueError("Generation or judge prompt changed; use a new --run-name")
    expected_sets = [{"id": row["id"], "conditions": selections[row["id"]]} for row in source]
    if shared.rows(folder / "selected_sets.jsonl") != expected_sets:
        raise ValueError("Selected predicate sets changed; use a new --run-name")
    hashes = {str(file): hashlib.sha256(Path(file).read_bytes()).hexdigest() for file in files}
    # Changes to shared implementation are not part of this narrowly allowed migration.
    for file, saved_hash in old.get("file_hashes", {}).items():
        if Path(file).parent == HERE or file == str(shared.path(settings["prompts"])):
            continue
        if file in hashes and hashes[file] != saved_hash:
            raise ValueError("Shared implementation changed; use a new --run-name")
    replacement = {"settings": settings, "source_ids": [row["id"] for row in source],
                   "source_hash": shared.digest(source), "file_hashes": hashes}
    backup = folder / "manifest_before_quality_only.json"
    if backup.exists():
        raise ValueError("Quality-only migration already exists; use a new --run-name")
    shared.save(backup, old)
    shared.save(folder / "quality_only_migration.json", {
        "reason": "Remove coverage evaluation and usage reporting; retain all generation/judge records",
        "verified": ["same source", "same selected graphs", "same generation/judge prompts",
                     "same model/decoding/judge settings", "unchanged shared implementation"],
        "previous_manifest_hash": shared.digest(old), "new_manifest_hash": shared.digest(replacement)})
    shared.save(manifest_file, replacement)


def request(llm, prompt, validator, settings, temperature=None):
    temperature = settings["llm"]["temperature"] if temperature is None else temperature
    for attempt in range(int(settings["parse_retries"]) + 1):
        raw = llm.generate(prompt, temperature=float(temperature))
        try:
            value = json.loads(raw)
            return validator(value), raw
        except (ValueError, TypeError, KeyError) as exc:
            if hasattr(llm, "record_validation_error"):
                llm.record_validation_error(prompt, raw, str(exc), attempt)
            llm.invalidate_cache(prompt, temperature=float(temperature))
            if attempt == int(settings["parse_retries"]):
                raise
    raise AssertionError("unreachable")


def require_object(value):
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def require_final(value):
    value = require_object(value)
    if not isinstance(value.get("final_explanation"), str) or not value["final_explanation"].strip():
        raise ValueError("Missing nonempty final_explanation")
    return value


def generate(settings, source, selections, folder, llm, methods=METHODS):
    prompts = PromptLibrary(folder / "prompts.yaml")
    translator = BackTranslator(llm, prompts)
    for method in methods:
        file = folder / f"generation_{method}.jsonl"
        saved = index(file)
        for position, row in enumerate(source, 1):
            row_id = row["id"]
            selected = selections[row_id][method]
            inputs = generation_inputs(row)
            predicates = [Predicate(**p) for p in selected["semantic_predicates"]]
            ids = [p.id for p in predicates]
            inputs["predicates"] = translator._format_predicates(predicates)
            signature = shared.digest({"inputs": inputs, "predicate_ids": ids})
            state = saved.get(row_id, {"id": row_id, "method": method, "fingerprint": signature,
                                        "candidate_id": selected["candidate_id"], "predicate_count": len(ids)})
            if state["fingerprint"] != signature:
                raise ValueError(f"Generation inputs changed: {method}/{row_id}")
            if state.get("status") == "complete":
                LOGGER.info("generate %s %d/%d saved: %s", method, position, len(source), row_id)
                continue
            try:
                if "evidence_plan" not in state:
                    prompt = prompts.format("R_star_evidence_plan", **inputs,
                                            predicate_ids=json.dumps(ids, ensure_ascii=False))
                    llm.set_request_context(instance_id=row_id, condition=method, pipeline_stage="plan")
                    plan, raw = request(llm, prompt, require_object, settings)
                    state.update(evidence_plan=translator._with_plan_accounting(plan, ids),
                                 plan_prompt=prompt, plan_response=raw, status="planned")
                    saved[row_id] = state
                    persist(file, saved)
                prompt = prompts.format("R_star_final", **inputs,
                                        evidence_plan=json.dumps(state["evidence_plan"], ensure_ascii=False, indent=2))
                llm.set_request_context(instance_id=row_id, condition=method, pipeline_stage="write")
                final, raw = request(llm, prompt, require_final, settings)
                text = final["final_explanation"].strip()
                state.update(status="complete", explanation=text, final_prompt=prompt, final_response=raw,
                             final=translator._with_final_accounting(final, ids, state["evidence_plan"], text))
                state.pop("error", None)
            except Exception as exc:
                state.update(status="failed", error=shared.safe_error(exc, getattr(llm, "api_key", None)))
                LOGGER.error("generate %s %s: %s", method, row_id, state["error"])
            saved[row_id] = state
            persist(file, saved)
            LOGGER.info("generate %s %d/%d %s: %s", method, position, len(source), state["status"], row_id)


def complete_panel(row_id, generated):
    if not all(generated[m].get(row_id, {}).get("status") == "complete" for m in METHODS):
        return None
    return {method: generated[method][row_id]["explanation"] for method in METHODS}


def generation_records(folder):
    return {method: index(folder / f"generation_{method}.jsonl") for method in METHODS}


def judge(settings, source, folder, llm):
    generated = generation_records(folder)
    file = folder / "joint_judge.jsonl"
    saved = index(file)
    prompts = PromptLibrary(folder / "prompts.yaml")
    for position, row in enumerate(source, 1):
        row_id = row["id"]
        panel = complete_panel(row_id, generated)
        if panel is None:
            LOGGER.info("judge %d/%d pending three generations: %s", position, len(source), row_id)
            continue
        signature = shared.digest(panel)
        state = saved.get(row_id, {"id": row_id, "fingerprint": signature, "passes": []})
        if state["fingerprint"] != signature:
            raise ValueError(f"Judged explanations changed: {row_id}")
        if state.get("status") == "complete":
            continue
        try:
            for repeat in range(len(state["passes"]), settings["judge"]["random_order_repeats"]):
                order = list(METHODS)
                random.Random(shared.digest([settings["judge"]["random_order_seed"], row_id, repeat])).shuffle(order)
                mapping = {f"Explanation {i}": label for i, label in enumerate(order, 1)}
                blocks = "\n\n".join(f"[{anon}]\n{panel[label]}" for anon, label in mapping.items())
                prompt = prompts.format("llm_judge", question=row["question"], explanations=blocks)
                llm.set_request_context(instance_id=row_id, condition="joint_evaluation", pipeline_stage=f"judge_{repeat}")
                scores, raw = request(llm, prompt, lambda v: parse_scores(v, mapping), settings, temperature=0)
                state["passes"].append({"mapping": mapping, "scores": scores, "prompt": prompt, "raw_response": raw})
                saved[row_id] = state
                persist(file, saved)
            state["scores"] = {method: {dim: mean(p["scores"][method][dim] for p in state["passes"])
                                         for dim in (*shared.DIMS, "overall")} for method in METHODS}
            state.update(status="complete")
            state.pop("error", None)
        except Exception as exc:
            state.update(status="failed", error=shared.safe_error(exc, getattr(llm, "api_key", None)))
            LOGGER.error("Judge %s: %s", row_id, state["error"])
        saved[row_id] = state
        persist(file, saved)
        LOGGER.info("judge %d/%d %s: %s", position, len(source), state["status"], row_id)


def validate_settings(settings):
    shared.ensure_no_keys(settings)
    if type(settings["source_size"]) is not int or settings["source_size"] < 1:
        raise ValueError("source_size must be a positive integer")
    for group, key in (("judge", "random_order_repeats"),
                       ("statistics", "bootstrap_samples"), ("statistics", "permutation_samples")):
        if type(settings[group][key]) is not int or settings[group][key] < 1:
            raise ValueError(f"{group}.{key} must be a positive integer")
    if type(settings["parse_retries"]) is not int or settings["parse_retries"] < 0:
        raise ValueError("parse_retries must be a nonnegative integer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/selection_ablation/config.yaml")
    parser.add_argument("--run-name", default="en200_selection")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--stage", choices=("prepare", "generate", "judge", "summarize", "all"), default="all")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS),
                        help="Generation arms only; evaluation always requires all three arms")
    args = parser.parse_args()
    settings = read_yaml(shared.path(args.config))
    validate_settings(settings)
    if args.limit is not None and not 1 <= args.limit <= settings["source_size"]:
        parser.error("--limit must be between 1 and source_size")
    folder = shared.run_folder(settings, args.run_name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with shared.run_lock(folder):
        handler = logging.FileHandler(folder / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(handler)
        source, selections = prepare(settings, folder)
        source = source[:args.limit] if args.limit else source
        LOGGER.info("Run directory: %s; requested: %d; stage: %s", folder, len(source), args.stage)
        if args.stage == "prepare":
            print(f"Validated {len(source)} requested / {settings['source_size']} frozen eligible records. No API calls.")
            return
        from experiments.selection_ablation.report import summarize
        try:
            if args.stage != "summarize":
                llm = StudyClient(settings, folder)
                if args.stage in ("all", "generate"):
                    generate(settings, source, selections, folder, llm, tuple(dict.fromkeys(args.methods)))
                if args.stage in ("all", "judge"):
                    judge(settings, source, folder, llm)
        finally:
            print(summarize(settings, source, selections, folder))


if __name__ == "__main__":
    main()

"""Measure the current full generation pipeline, without evaluation or local cache."""

import argparse
import copy
import csv
import json
import logging
import random
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from experiments.review_utils import (
    MeasuredClient, TaggedPrompts, append, distribution, ensure_no_keys, freeze, implementation_files,
    latex, number, path, read_yaml, rows, run_folder, run_lock, safe_error, save, source_pool, usage,
)
from src.codegen.generator import CodeGenerator
from src.explanations.ast_backtranslator import ASTBackTranslationExplainer
from src.explanations.backtranslator import BackTranslator
from src.explanations.code_explainer import CodeExplainer
from src.explanations.direct import DirectExplainer
from src.main import run_instance

LOG = logging.getLogger(__name__)


class TrackedGenerator(CodeGenerator):
    last_code = None

    def generate_code(self, *args, **kwargs):
        self.last_code = None
        self.last_code = super().generate_code(*args, **kwargs)
        return self.last_code

    def repair_code(self, *args, **kwargs):
        self.last_code = super().repair_code(*args, **kwargs)
        return self.last_code


class TimedDirect(DirectExplainer):
    def generate(self, question):
        started = time.perf_counter()
        try:
            return super().generate(question)
        finally:
            self.llm.direct_seconds = time.perf_counter() - started


def prepare(settings, folder):
    source = [{key: row.get(key) for key in ("id", "dataset", "question", "choices", "P_gold")}
              for row in source_pool(settings)]
    random.Random(int(settings["selection_seed"])).shuffle(source)
    generation = read_yaml(path(settings["generation_config"]))
    generation.update(skip_eval=True, skip_ablation=True, mock_llm=False)
    generation["llm"] = copy.deepcopy(settings["llm"])
    ensure_no_keys(generation)
    prompt_file = path(generation.get("prompt_path", "configs/prompts.yaml"))
    overlay_file = path(generation["predicate_distillation"]["set_level"]["prompt_path"])
    if generation["predicate_distillation"].get("strategy") != "set_level_best_of_k":
        raise ValueError("This efficiency study expects the full set-level pipeline")
    templates = {**read_yaml(prompt_file), **read_yaml(overlay_file)}
    required = ["code_reasoning_spec", "code_generation", "code_repair", "R_A_direct_explanation",
                "R_B_code_explanation", "R_C_ast_backtranslation", "predicate_distillation",
                "predicate_distillation_repair", "R_star_evidence_plan", "R_star_final",
                "predicate_set_evaluator", "predicate_set_refinement", "predicate_set_response_repair",
                *generation["predicate_distillation"]["set_level"]["perspective_prompts"]]
    inputs = {key: "EXAMPLE" for key in ("question", "reasoning_spec", "code", "error", "ast_structure",
              "predicate_ids", "predicates", "original_prompt", "validation_error", "R_A", "R_B", "R_C",
              "runtime_answer", "evidence_plan", "candidate_sets", "evaluation_pass", "evaluator_critiques", "top_candidates")}
    for name in required:
        if not isinstance(templates.get(name), str) or not templates[name].strip():
            raise ValueError(f"Missing prompt for full pipeline: {name}")
        templates[name].format(**inputs)
    files = [path(settings["source_results"]), path(settings["generation_config"]), prompt_file, overlay_file,
             *implementation_files(__file__)]
    freeze(folder, settings, source, files)
    for origin, target in ((prompt_file, "prompts_snapshot.yaml"), (overlay_file, "predicate_prompts_snapshot.yaml")):
        snapshot = folder / target
        if not snapshot.exists():
            snapshot.write_text(origin.read_text())
    save(folder / "generation_config.json", generation)
    return source, generation


def components(config, folder, client):
    prompts = TaggedPrompts(folder / "prompts_snapshot.yaml", client)
    predicate_prompts = TaggedPrompts(folder / "prompts_snapshot.yaml", client,
                                    overlay_paths=[folder / "predicate_prompts_snapshot.yaml"])
    return {"llm": client, "prompts": prompts, "predicate_prompts": predicate_prompts,
            "code_generator": TrackedGenerator(client, prompts), "direct": TimedDirect(client, prompts),
            "code_explainer": CodeExplainer(client, prompts),
            "ast_backtranslator": ASTBackTranslationExplainer(client, prompts),
            "backtranslator": BackTranslator(client, prompts)}


def measure(source, config, folder, client, retry_failed=False):
    saved = {row["id"]: row for row in rows(folder / "measurements.jsonl")}
    parts = components(config, folder, client)
    for index, original in enumerate(source, 1):
        previous = saved.get(original["id"])
        if previous and (previous["status"] == "complete" or not retry_failed):
            LOG.info("Progress %d/%d reused checkpoint: %s status=%s", index, len(source), original["id"], previous["status"])
            continue
        attempt = 1 + (previous or {}).get("attempt", 0)
        client.set_request_context(instance_id=original["id"], attempt=attempt, experiment="efficiency")
        client.direct_seconds = None
        start_event = len(client.events)
        started = time.perf_counter()
        LOG.info("Progress %d/%d started: %s", index, len(source), original["id"])
        instance = SimpleNamespace(**original, metadata={}, gold_answer=None, gold_reasoning=[],
                                   gold_predicates=original["P_gold"])
        result, error = None, None
        try:
            result = run_instance(instance, config, parts)
        except Exception as exc:
            error = safe_error(exc, client.api_key)
            LOG.exception("Pipeline failed: %s", original["id"])
        elapsed = time.perf_counter() - started
        events = client.events[start_event:]
        complete = bool(result and result.get("statistics_eligible") is True and result.get("R_star"))
        record = {"id": original["id"], "attempt": attempt,
                  "status": "complete" if complete else "failed", "wall_seconds": elapsed,
                  "direct_wall_seconds": client.direct_seconds,
                  "failure_reason": (result or {}).get("skip_reason") or error,
                  "usage": usage(events),
                  "direct_usage": usage([event for event in events if event.get("stage") == "R_A_direct_explanation"]),
                  "stage_usage": {stage: usage([event for event in events if event.get("stage") == stage])
                                  for stage in sorted({event.get("stage", "other") for event in events})}}
        record["local_overhead_seconds"] = max(0, elapsed - record["usage"]["request_seconds"])
        save(folder / "instances" / (str(source.index(original) + 1).zfill(3) + ".json"),
             {"measurement": record, "pipeline_result": result, "error": error,
              "generated_code_before_execution": getattr(parts["code_generator"], "last_code", None)})
        append(folder / "measurements.jsonl", record)
        saved[original["id"]] = record
        LOG.info("Progress %d/%d %s: %s seconds=%.1f API_responses=%d tokens=%s", index, len(source),
                 record["status"], original["id"], elapsed, record["usage"]["api_responses"], record["usage"]["total_tokens"])
        client.events.clear()


def summarize(source, folder):
    latest = {row["id"]: row for row in rows(folder / "measurements.jsonl")}
    selected = [latest[row["id"]] for row in source if row["id"] in latest]
    successful = [row for row in selected if row["status"] == "complete"]
    events = [event for event in rows(folder / "api_events.jsonl")
              if event.get("instance_id") in {row["id"] for row in source}]
    methods = {}
    for name, usage_key, time_key in (("R_star_pipeline", "usage", "wall_seconds"),
                                     ("R_A_within_pipeline", "direct_usage", "direct_wall_seconds")):
        methods[name] = {key: distribution([row[usage_key].get(key) for row in successful])
                         for key in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens",
                                     "provider_cached_input_tokens", "api_responses", "logical_calls", "transport_retries")}
        methods[name]["latency_seconds"] = distribution([row.get(time_key) for row in successful])
    methods["R_star_pipeline"]["local_overhead_seconds"] = distribution([
        row.get("local_overhead_seconds") for row in successful])
    stages = sorted({stage for row in selected for stage in row["stage_usage"]})
    stage_summary = {stage: {key: distribution([row["stage_usage"][stage].get(key) for row in successful
                                               if stage in row["stage_usage"]])
                             for key in ("prompt_tokens", "completion_tokens", "total_tokens", "request_seconds", "api_responses")}
                     for stage in stages}
    summary = {"requested_n": len(source), "attempted_n": len(selected), "completed_n": len(successful),
               "pending_ids": [row["id"] for row in source if row["id"] not in latest],
               "failures": [{"id": row["id"], "reason": row["failure_reason"]} for row in selected if row["status"] != "complete"],
               "failure_counts": dict(Counter(row["failure_reason"] for row in selected if row["status"] != "complete")),
               "methods_successful_paired_cohort": methods, "stages_successful_cohort": stage_summary,
               "all_attempts_spend": usage(events),
               "scope": {"generation_only": True, "local_response_cache": False,
                         "evaluation_and_gold_annotation_calls": False, "serial_instances": True,
                         "historical_regeneration_claim": False,
                         "direct_cost_is_subset_of_full_cost": True,
                         "provider_prompt_caching": "Not disabled; returned cached-input tokens are recorded",
                         "tokens": "Provider usage; reasoning tokens are a subset of completion, not added twice",
                         "latency": "End-to-end serial generation including CPU, network, retries; excludes study preparation"}}
    save(folder / "summary.json", summary)
    lines = ["# EntailmentBank Generation Efficiency", "",
             f"Requested {len(source)}; attempted {len(selected)}; completed {len(successful)}; failed {len(summary['failures'])}.", "",
             "| Method | N | Input tokens | Output tokens | Total tokens | Latency mean (s) | Median (s) | P90 (s) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, values in methods.items():
        lines.append(f"| {name} | {len(successful)} | " + " | ".join(number(values[key]["mean"])
                     for key in ("prompt_tokens", "completion_tokens", "total_tokens")) + " | "
                     + " | ".join(number(values["latency_seconds"][key]) for key in ("mean", "median", "p90")) + " |")
    lines.extend(["", "All token means expose their known-N in summary.json; absent provider usage is not treated as zero.",
                  "RA is a measured substage of R*, not an additional separately generated baseline.",
                  "Local response caching is disabled. Server prompt caching may still occur.",
                  "Reported token totals cover returned provider usage; failed transport attempts may have unreported usage.",
                  "This measures the current frozen configuration, not exact reproduction of an unversioned historical prompt.", "",
                  "## Stage Breakdown", "", "| Stage | N | Input | Output | Total | Request seconds | API responses |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for stage, values in stage_summary.items():
        lines.append(f"| {stage} | {values['total_tokens']['n']} | " + " | ".join(number(values[key]["mean"])
                     for key in ("prompt_tokens", "completion_tokens", "total_tokens", "request_seconds", "api_responses")) + " |")
    lines.extend(["", "## Failures", "", *[f"- {item['id']}: {item['reason']}" for item in summary["failures"]]])
    (folder / "tables.md").write_text("\n".join(lines) + "\n")
    tex = [r"% Successful paired cohort. Generation only; RA is a substage of R*.",
           r"\begin{tabular}{lrrrrrr}", r"\hline",
           r"Method & N & Input & Output & Total & Mean seconds & P90 seconds \\", r"\hline"]
    for name, values in methods.items():
        tex.append(" & ".join([latex(name), str(len(successful)), *[number(values[key]["mean"])
                   for key in ("prompt_tokens", "completion_tokens", "total_tokens")],
                   number(values["latency_seconds"]["mean"]), number(values["latency_seconds"]["p90"])]) + r" \\")
    tex.extend([r"\hline", r"\end{tabular}"])
    (folder / "tables.tex").write_text("\n".join(tex) + "\n")
    with (folder / "per_instance.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "status", "attempt", "wall_seconds", "prompt_tokens", "completion_tokens", "total_tokens", "api_responses", "failure_reason"])
        writer.writeheader()
        for row in selected:
            writer.writerow({**{key: row.get(key) for key in ("id", "status", "attempt", "wall_seconds", "failure_reason")},
                             **{key: row["usage"].get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens", "api_responses")}})
    print("\n".join(lines[:10]), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/efficiency_audit/config.yaml")
    parser.add_argument("--run-name", default="entailmentbank_efficiency_20")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--stage", choices=("prepare", "run", "summarize", "all"), default="all")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    settings = read_yaml(path(args.config))
    limit = args.limit if args.limit is not None else int(settings.get("limit", 20))
    if not 0 < limit <= int(settings["source_size"]):
        parser.error("--limit must be between 1 and source_size")
    folder = run_folder(settings, args.run_name)
    with run_lock(folder):
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            handlers=[logging.StreamHandler(), logging.FileHandler(folder / "run.log")])
        source, generation = prepare(settings, folder)
        source = source[:limit]
        if args.stage in {"run", "all"}:
            measure(source, generation, folder, MeasuredClient(settings["llm"], folder), args.retry_failed)
        if args.stage != "prepare":
            result = summarize(source, folder)
            if args.stage in {"run", "all"} and result["completed_n"] != len(source):
                raise SystemExit(1)
        LOG.info("Saved in %s", folder)


if __name__ == "__main__":
    main()

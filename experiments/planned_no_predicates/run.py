"""Generate the planned no-predicate ablation and jointly judge it against Full only."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any

from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.utils.hashing import stable_hash
from src.utils.io import read_jsonl, read_yaml, write_json


ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)
NEW = "minus_P_ess_with_plan"
EXISTING = ("Rstar_complete",)
DIMS = ("clarity", "completeness", "coherence", "faithfulness")


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_records(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path) if path.exists() else []
    result = {str(row["id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return result


def persist(path: Path, records: dict[str, Any], ids: list[str]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            for row_id in dict.fromkeys([*ids, *records]):
                if row_id in records:
                    handle.write(json.dumps(records[row_id], ensure_ascii=False) + "\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def load_source(settings: dict[str, Any]) -> list[dict[str, Any]]:
    main = load_records(project_path(settings["source_results"]))
    rows = [row for row in main.values() if row.get("statistics_eligible") is True]
    size = int(settings["source_size"])
    if size < 1 or len(rows) < size:
        raise ValueError(f"Expected {size} eligible source instances, found {len(rows)}")
    source = []
    for row in rows[:size]:
        row_id = str(row["id"])
        if row.get("execution", {}).get("success") is not True:
            raise ValueError(f"Eligible source has unsuccessful execution: {row_id}")
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ("question", "R_A", "R_B", "R_C", "R_star")):
            raise ValueError(f"Missing required frozen text: {row_id}")
        if "answer" not in row["execution"]:
            raise ValueError(f"Missing program answer: {row_id}")
        source.append({"id": row_id, "dataset": row.get("dataset"), "question": row["question"],
                       "runtime_answer": row["execution"]["answer"],
                       **{key: row[key] for key in ("R_A", "R_B", "R_C")},
                       "existing_explanations": {"Rstar_complete": row["R_star"]}})
    return source


def prepare(settings: dict[str, Any], source: list[dict[str, Any]], run_dir: Path) -> None:
    paths = {"source_results": project_path(settings["source_results"]),
             "prompts": project_path(settings["prompts"]), "runner": Path(__file__)}
    judge_text = read_yaml(project_path(settings["evaluation_prompts"]))["llm_judge"]
    manifest = {"design": "planned_no_predicates_vs_frozen_full_only",
                "judge_conditions": [*EXISTING, NEW],
                "settings": settings, "source_ids": [row["id"] for row in source],
                "input_hashes": {name: stable_hash(path.read_text(encoding="utf-8")) for name, path in paths.items()},
                "judge_prompt_hash": stable_hash(judge_text),
                "caveat": "Frozen explanations may use a different historical provider/prompt; this is not a fresh matched-provider full-pipeline experiment."}
    path = run_dir / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Inputs, prompts, or settings changed; use a new --run-name")
    if not path.exists():
        write_json(path, manifest)
        write_json(run_dir / "source_snapshot.json", source)
        (run_dir / "generation_prompts.yaml").write_text(paths["prompts"].read_text(encoding="utf-8"), encoding="utf-8")
        write_json(run_dir / "evaluation_prompt.json", {"llm_judge": judge_text})


def generation_inputs(row: dict[str, Any]) -> dict[str, str]:
    # Explicit allowlist: never pass saved predicates, plans, code, or gold annotations.
    return {"question": row["question"], "runtime_answer": json.dumps(row["runtime_answer"], ensure_ascii=False),
            **{key: row[key] for key in ("R_A", "R_B", "R_C")}}


def parse_plan(value: Any) -> dict[str, Any]:
    if isinstance(value, dict) and ("summary" in value or "useful_points" in value):
        if any(key in value for key in ("global_strategy", "ordered_steps")):
            raise ValueError("Do not mix outline and structured-plan formats")
        if not isinstance(value.get("summary"), str) or not value["summary"].strip():
            raise ValueError("Outline summary must be a nonempty string")
        points = value.get("useful_points")
        if not isinstance(points, list) or not points:
            raise ValueError("Outline useful_points must be a nonempty list")
        for point in points:
            if not isinstance(point, dict) or not isinstance(point.get("claim"), str) or not point["claim"].strip():
                raise ValueError("Each outline point must contain a nonempty claim")
        # Forward the actual outline without inventing step IDs, sources, or dependencies.
        return value
    if not isinstance(value, dict) or not isinstance(value.get("global_strategy"), str):
        raise ValueError("Expected summary/useful_points outline or global_strategy/ordered_steps plan")
    steps = value.get("ordered_steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Plan ordered_steps must be nonempty")
    seen: set[str] = set()
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Plan step must be an object")
        step_id = step.get("step_id")
        if not isinstance(step_id, str) or not step_id.strip() or step_id in seen:
            raise ValueError("Plan step IDs must be nonempty and unique")
        if not isinstance(step.get("claim"), str) or not step["claim"].strip():
            raise ValueError("Plan claim must be nonempty")
        deps, sources = step.get("depends_on_steps"), step.get("sources")
        if not isinstance(deps, list) or any(not isinstance(dep, str) or dep not in seen for dep in deps):
            raise ValueError("Plan dependencies must refer to earlier steps")
        if not isinstance(sources, list) or not sources or any(
                source not in ("Task", "R_A", "R_B", "R_C") for source in sources):
            raise ValueError("Plan sources must identify only the available task/drafts")
        seen.add(step_id)
    return value


def parse_final(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or not isinstance(value.get("final_explanation"), str) or not value["final_explanation"].strip():
        raise ValueError("Missing final_explanation")
    return value


def parse_scores(value: Any, mapping: dict[str, str]) -> dict[str, dict[str, float]]:
    raw = value.get("scores") if isinstance(value, dict) else None
    if not isinstance(raw, dict) or set(raw) != set(mapping):
        raise ValueError("Judge must score exactly the anonymous labels")
    result = {}
    for anonymous, label in mapping.items():
        item = raw[anonymous]
        if not isinstance(item, dict) or any(dim not in item for dim in DIMS):
            raise ValueError("Judge omitted score dimensions")
        scores = {dim: item[dim] for dim in DIMS}
        if any(isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
               or not 0 <= score <= 100 for score in scores.values()):
            raise ValueError("Judge scores must be finite numbers in [0,100]")
        result[label] = {**scores, "overall": mean(scores.values())}
    return result


def request(llm: LLMClient, prompt: str, validator: Any, settings: dict[str, Any]) -> tuple[Any, str]:
    temperature = float(settings["llm"]["temperature"])
    for attempt in range(int(settings.get("parse_retries", 1)) + 1):
        raw = llm.generate(prompt, temperature=temperature)
        try:
            return validator(json.loads(raw)), raw
        except (ValueError, TypeError, KeyError):
            llm.invalidate_cache(prompt, temperature=temperature)
            if attempt == int(settings.get("parse_retries", 1)):
                raise
    raise AssertionError("unreachable")


def generate(settings: dict[str, Any], source: list[dict[str, Any]], run_dir: Path, llm: LLMClient) -> None:
    path = run_dir / "generation.jsonl"
    saved = load_records(path)
    ids = [row["id"] for row in source]
    prompts = PromptLibrary(run_dir / "generation_prompts.yaml")
    for index, row in enumerate(source, 1):
        state = saved.get(row["id"], {"id": row["id"], "label": NEW})
        if state.get("status") == "complete":
            LOGGER.info("generate %d/%d cached %s", index, len(source), row["id"])
            continue
        try:
            inputs = generation_inputs(row)
            if "evidence_plan" not in state:
                prompt = prompts.format("no_predicate_plan", **inputs)
                llm.set_request_context(instance_id=row["id"], pipeline_stage="no_predicate_plan")
                state["evidence_plan"], state["plan_response"] = request(llm, prompt, parse_plan, settings)
                state["plan_prompt"] = prompt
                state["status"] = "planned"
                saved[row["id"]] = state
                persist(path, saved, ids)
            prompt = prompts.format("no_predicate_final", **inputs, evidence_plan=json.dumps(state["evidence_plan"], ensure_ascii=False))
            llm.set_request_context(instance_id=row["id"], pipeline_stage="no_predicate_final")
            final, raw = request(llm, prompt, parse_final, settings)
            state.update({"status": "complete", "final": final, "explanation": final["final_explanation"].strip(),
                          "final_prompt": prompt, "final_response": raw, "generation_mode": "evidence_plan_then_final",
                          "included_sources": ["Task", "program_answer", "R_A", "R_B", "R_C"]})
            state.pop("error", None)
        except Exception as exc:
            LOGGER.exception("Generation failed: %s", row["id"])
            state.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        saved[row["id"]] = state
        persist(path, saved, ids)
        LOGGER.info("generate %d/%d %s %s", index, len(source), row["id"], state["status"])


def judge(settings: dict[str, Any], source: list[dict[str, Any]], run_dir: Path, llm: LLMClient) -> None:
    generated = load_records(run_dir / "generation.jsonl")
    path = run_dir / "joint_judge.jsonl"
    saved = load_records(path)
    ids = [row["id"] for row in source]
    template = json.loads((run_dir / "evaluation_prompt.json").read_text(encoding="utf-8"))["llm_judge"]
    for index, row in enumerate(source, 1):
        parent = generated.get(row["id"], {})
        if parent.get("status") != "complete":
            LOGGER.info("judge %d/%d pending generation %s", index, len(source), row["id"])
            continue
        explanations = {"Rstar_complete": row["existing_explanations"]["Rstar_complete"], NEW: parent["explanation"]}
        signature = stable_hash(explanations)
        state = saved.get(row["id"], {"id": row["id"], "passes": [], "fingerprint": signature})
        if state["fingerprint"] != signature:
            raise ValueError(f"Explanations changed: {row['id']}")
        if state.get("status") == "complete":
            continue
        try:
            for pass_index in range(len(state["passes"]), int(settings["judge"]["random_order_repeats"])):
                labels = list(explanations)
                random.Random(stable_hash({"id": row["id"], "pass": pass_index,
                                           "seed": settings["judge"]["random_order_seed"]})).shuffle(labels)
                mapping = {f"Explanation {i}": label for i, label in enumerate(labels, 1)}
                blocks = "\n\n".join(f"[{anon}]\n{explanations[label]}" for anon, label in mapping.items())
                prompt = template.format(question=row["question"], explanations=blocks)
                llm.set_request_context(instance_id=row["id"], pipeline_stage=f"joint_judge_{pass_index}")
                scores, raw = request(llm, prompt, lambda value: parse_scores(value, mapping), settings)
                state["passes"].append({"mapping": mapping, "scores": scores, "prompt": prompt, "raw_response": raw})
                saved[row["id"]] = state
                persist(path, saved, ids)
            state["scores"] = {label: {dim: mean(p["scores"][label][dim] for p in state["passes"])
                                       for dim in (*DIMS, "overall")} for label in explanations}
            state["status"] = "complete"
            state.pop("error", None)
        except Exception as exc:
            LOGGER.exception("Judge failed: %s", row["id"])
            state.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        saved[row["id"]] = state
        persist(path, saved, ids)
        LOGGER.info("judge %d/%d %s %s", index, len(source), row["id"], state["status"])


def summarize(source: list[dict[str, Any]], run_dir: Path) -> str:
    ids = {row["id"] for row in source}
    generation = load_records(run_dir / "generation.jsonl")
    judged = [row for row in load_records(run_dir / "joint_judge.jsonl").values()
              if row["id"] in ids and row.get("status") == "complete"
              and set(row.get("scores", {})) == {*EXISTING, NEW}]
    summary: dict[str, Any] = {"requested_n": len(source), "jointly_judged_n": len(judged),
                              "generation_complete_n": sum(generation.get(i, {}).get("status") == "complete" for i in ids),
                              "included_ids": [row["id"] for row in judged], "methods": {}}
    lines = [f"Requested: {len(source)}; jointly judged: {len(judged)}. All rows use the same paired instances.", "",
             "| Method | N | Clarity | Completeness | Coherence | Faithfulness | Overall | Delta vs Full | Full W/T/L |",
             "|:--|--:|--:|--:|--:|--:|--:|--:|:--|"]
    for label in (*EXISTING, NEW):
        scores = {dim: mean(row["scores"][label][dim] for row in judged) if judged else None
                  for dim in (*DIMS, "overall")}
        deltas = [row["scores"][label]["overall"] - row["scores"]["Rstar_complete"]["overall"] for row in judged]
        wtl = [sum(d < -1e-9 for d in deltas), sum(abs(d) <= 1e-9 for d in deltas), sum(d > 1e-9 for d in deltas)]
        delta = mean(deltas) if deltas else None
        summary["methods"][label] = {"n": len(judged), "scores": scores, "delta_vs_full": delta, "full_wtl": wtl}
        values = [label, str(len(judged)), *(f"{scores[dim]:.2f}" if scores[dim] is not None else "n/a" for dim in (*DIMS, "overall")),
                  f"{delta:+.2f}" if delta is not None else "n/a", "/".join(map(str, wtl))]
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", "Full W/T/L means Full wins/ties/loses against the row. Delta is row minus Full.",
              "Old explanations are frozen; all displayed scores are newly judged together, not copied from old tables.",
              "This is an incremental planning ablation, not a matched-provider regeneration of every condition."]
    write_json(run_dir / "summary.json", summary)
    table = "\n".join(lines) + "\n"
    (run_dir / "results_table.md").write_text(table, encoding="utf-8")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/planned_no_predicates/config.yaml")
    parser.add_argument("--run-name", default="en200_plan_vs_full")
    parser.add_argument("--stage", choices=("all", "prepare", "generate", "judge", "summarize"), default="all")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("--run-name must be a single folder name")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = read_yaml(project_path(args.config))
    if int(settings["judge"]["random_order_repeats"]) < 1 or int(settings.get("parse_retries", 1)) < 0:
        parser.error("Judge repeats must be positive and parse retries nonnegative")
    source = load_source(settings)
    if args.limit is not None and not 1 <= args.limit <= len(source):
        parser.error(f"--limit must be between 1 and {len(source)}")
    run_dir = project_path(settings["output_root"]) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    logging.getLogger().addHandler(handler)
    prepare(settings, source, run_dir)
    source = source[:args.limit] if args.limit is not None else source
    LOGGER.info("Run directory: %s; requested instances: %d", run_dir, len(source))
    if args.stage in ("all", "generate", "judge"):
        if not os.getenv("OPENAI_API_KEY"):
            parser.error("OPENAI_API_KEY is required; mock generation is disabled")
        options = {key: value for key, value in settings["llm"].items() if key not in ("temperature", "max_tokens")}
        llm = LLMClient(**options, default_max_tokens=int(settings["llm"]["max_tokens"]),
                        mock=False, cache_dir=run_dir / "cache",
                        saturation_log_path=run_dir / "token_saturation.jsonl")
        if args.stage in ("all", "generate"):
            generate(settings, source, run_dir, llm)
        if args.stage in ("all", "judge"):
            judge(settings, source, run_dir, llm)
    if args.stage != "prepare":
        print(summarize(source, run_dir))


if __name__ == "__main__":
    main()

# Full-Pipeline Efficiency Audit

This study reruns generation, not the evaluation pipeline, on a fixed random subset of the 200 EntailmentBank source records. The default is 20 instances, not the first/hardest 20. Set `--limit 200` to measure all 200. The main project, original explanations, existing caches, and previous experimental results are not changed.

## Configuration

- `config.yaml`: source results, selection seed, generation configuration, model, endpoint, key environment variable, token cap, and retry policy.
- The default endpoint is `https://api.openai.com/v1`. Set `OPENAI_API_KEY` in the shell; never put a key in YAML. The historical source run used a relay, so this measures the configured official endpoint rather than reproducing its historical provider latency. The external-judge study keeps its separate Juai endpoint and key.
- `generation_config` points to the current full set-level configuration. Its original main and set-level prompt files are copied into the new run directory before generation. Edit the existing prompt files or point the configuration elsewhere before starting a new named run.
- The source pool consists of the existing 200 eligible records in `AB3_en200`. Selection uses seed 2026 and is independent of answers or quality scores. No replacements are chosen if a new API generation fails.

## Run

From the project root:

```bash
export OPENAI_API_KEY='your_openai_api_key'

# Offline preparation only: validates the source and prompts, with no API calls.
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.efficiency_audit.run \
  --stage prepare --limit 20 --run-name entailmentbank_efficiency_20

# Real API measurements.
/home/huadong/ICRAG-EXP/.conda/bin/python -u -m experiments.efficiency_audit.run \
  --stage all --limit 20 --run-name entailmentbank_efficiency_20

# Background alternative.
LIMIT=20 RUN_NAME=entailmentbank_efficiency_20 \
  bash experiments/efficiency_audit/run_background.sh
tail -F background_logs/efficiency_audit/entailmentbank_efficiency_20.console.log
```

Do not start the foreground and background alternatives simultaneously. The process holds a run lock; the launcher also checks its PID file. Source, configuration, prompt, or implementation changes require a new run name. Existing names never silently mix versions. API-key rotation does not require a new name.

Rerunning the same command resumes completed instance checkpoints without re-billing them. This is not an LLM response cache: each newly measured instance uses real requests for its entire generation pipeline. Failed instances are retained and not automatically rerun. Add `--retry-failed` to deliberately retry them; all earlier attempt costs remain in the event log. Increase `--limit` under the same name to extend the same shuffled source sequence. Lowering the limit does not delete earlier instance results.

## What Is Measured

The current specification-to-code, execution, AST/trace extraction, slicing/runtime merge, set-level predicate optimization, RA/RB/RC generation, and plan-to-write R* are run using the existing core implementation. Call counts are measured rather than hard-coded as 15. Explanation judging, gold importance annotation, coverage matching, predicate evaluation, and ablation are disabled. Dataset references are not sent to generation prompts.

- End-to-end latency includes generation calls, local CPU work, network delays, and retries. Instances run serially. Preparation is outside the timing.
- Input, output, total, reasoning, and provider-cached input tokens come from returned API usage, not an estimated tokenizer. Reasoning tokens are not added on top of output tokens.
- Requested temperature and the parameters actually sent are recorded separately. Some model families omit unsupported temperature parameters in the existing core client.
- Local response caching is disabled. The relay/provider may still use server-side prompt caching; returned cached-input counts are retained. The endpoint alias does not independently authenticate the backend model.
- Missing provider usage is unknown, not zero. Returned-response totals do not prove what an interrupted or failed network request was billed; retries, errors, and unfinished requests are listed.
- RA cost and latency are measured within the full pipeline and shown on the same successful paired cohort. They are a subset of the full cost, not a second independently generated baseline.
- Primary means describe the latest completed attempts on this selected subset. All-attempt cost and failure statistics remain separate. This is not full-benchmark efficiency conditional on all original task difficulties.
- This measures the frozen *current* configuration. It must not be presented as exact reproduction of a historical prompt that was not saved.

## Results

`experiments/efficiency_audit/runs/<run-name>/` contains:

| File | Contents |
| --- | --- |
| `tables.md` / `tables.tex` | RA vs R* cost/latency table, stage breakdown, failure details; LaTeX is a tabular fragment |
| `summary.json` | Counts; mean/median/P90 latency; known-N for each token field; all-attempt spend |
| `per_instance.csv` | Per-instance status, input/output/total tokens, latency, requests, failure reason |
| `api_events.jsonl` | Timestamped actual requests/responses, usage, prompt, decoding settings, retries, truncation |
| `measurements.jsonl` | Append-only instance attempts and per-stage measurements |
| `instances/*.json` | New pipeline outputs, measured attempt, and generated code retained even if execution fails |
| `manifest.json`, `generation_config.json` | Frozen source/configuration/code hashes and actual measurement settings |
| `source_snapshot.jsonl`, prompt snapshots | Selected source sequence and actual prompt versions |
| `environment.json`, `run.log` | Python/host context and live progress |

After completion, rebuild the tables without API requests:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.efficiency_audit.run \
  --stage summarize --limit 20 --run-name entailmentbank_efficiency_20
```

For the paper, report the actual measured N, input/output means, latency conditions, failures, and prompt/model snapshot. Do not infer unknown usage or replace failed cases with successful ones.

# Independent Judges on Existing EntailmentBank Explanations

This study judges the existing 200 pairs of RA and R* from `AB3_en200`. It never reruns their generation, predicate extraction, or coverage measurement. All source text is frozen before judging.

For manual evaluation on model websites without configuring APIs, use [WEB_README.md](WEB_README.md). The exported `web_package/judge_upload.zip` contains only blinded task batches and the prompt; keep the private method mapping local.

## Configure Two Models

Edit `experiments/external_judges/config.yaml`, filling `judges.external_1.model` and `judges.external_2.model` with exact IDs supported by your relay. Both default to `https://cdn.juaiapi.com/v1` and read `JUAI_API_KEY`. They can have different endpoints and key environment variables. The client expects OpenAI-compatible Chat Completions responses; native Anthropic/Gemini API formats are not used.

Use two genuinely different, non-GPT model families to address cross-family evaluation. These fields intentionally default to null: the module refuses to guess a model or silently use GPT. Routing aliases and the relay's advertised identities cannot independently prove which backend was used; record the declared IDs and endpoints accurately.

The optional `reference_luna` entry is disabled by default. You may explicitly select it without editing `enabled`, allowing Luna to be evaluated in exactly the same two-candidate panels. This is more comparable than copying an old score from a four-candidate main-experiment panel. Its endpoint defaults to the official API and reads `OPENAI_API_KEY`; change those fields before the first run if desired.

Configure both external models before starting a named run. Changing model, prompt, source, decoding, or implementation requires a new name; changing only `--limit`, `--judges`, or the key value does not. Never store literal API keys in configuration.

## Protocol

- Input contains only the task and the existing two explanation texts. No gold answer, proof, code, predicates, original scores, model identity, or method labels are supplied to the judge.
- `prompts.yaml` exposes the same four-dimensional 0-100 rubric used in the supplementary comparisons. Its criteria and scoring standard are not changed to favor a method. It returns scores only; Overall is computed outside the model.
- Each instance has two complementary candidate orders per block. The initial order uses a fixed seed and task ID; the second is reversed. Both judges receive identical panels and orders. With `repeat_blocks: 1`, each judge makes 400 valid scoring calls for 200 instances, before retries.
- JSON/schema errors are retried as configured and then saved as failures. There are no 80-point or other default scores. A pair is included only after every configured pass succeeds. Scores are averaged over all passes after mapping anonymous labels back to methods.
- Raw text is never truncated for length matching or changed to hide its content. Anonymous labels do not guarantee that stylistic clues cannot reveal a method.
- Overall is the primary endpoint. Criterion-level tests are supplementary and unadjusted for multiple comparisons.
- Requested decoding settings and the actual sent parameters are recorded in API events. A configured temperature is not falsely reported as transmitted if the core client omits it for a particular model family.

## Run

From the project root, after filling the two model IDs:

```bash
export JUAI_API_KEY='your_juai_api_key'

# Offline validation and snapshots only.
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.external_judges.run \
  --stage prepare --limit 200 --run-name entailmentbank_external_200

# Both configured external judges, 200 pairs each.
/home/huadong/ICRAG-EXP/.conda/bin/python -u -m experiments.external_judges.run \
  --stage all --limit 200 --run-name entailmentbank_external_200

# Background alternative.
LIMIT=200 RUN_NAME=entailmentbank_external_200 \
  bash experiments/external_judges/run_background.sh
tail -F background_logs/external_judges/entailmentbank_external_200.console.log
```

The two models run sequentially by default, limiting concurrent API load. Do not start two processes on the same named run. Every valid pass is checkpointed; restarting after a failure or interruption reuses those passes and calls only missing passes. Failed pending passes are retried on restart. No cross-run response cache is used. Reducing a limit does not erase saved later rows.

Single-model debugging and later optional Luna comparison:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.external_judges.run \
  --stage all --judges external_1 --limit 5 --run-name entailmentbank_external_200

/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.external_judges.run \
  --stage all --judges reference_luna --limit 200 --run-name entailmentbank_external_200

/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.external_judges.run \
  --stage summarize --judges external_1,external_2,reference_luna \
  --limit 200 --run-name entailmentbank_external_200
```

For a five-case API smoke test, use the five-case command first and then extend to 200 under the same name. It is a prefix of the fixed 200-task source pool, not a random development set for prompt tuning. Keep any deliberate tuning on separately designated instances and do not select cases based on R* advantage.

## Results

`experiments/external_judges/runs/<run-name>/` contains:

| File | Contents |
| --- | --- |
| `tables.md` | Per-judge Overall and criterion means, paired deltas/95% CI/p, W/T/L, common-cohort sensitivity, order effects, agreement, usage/completion |
| `tables.tex` | Paper-ready Overall table fragment |
| `summary.json` | Full precision statistics, exact complete/common IDs, failures/pending cases, usage, settings |
| `per_instance.csv` | Both explanations' four dimensions and Overall, delta, lengths, status, judge |
| `<judge>/judgments.jsonl` | Every pair's anonymous mappings, full prompts/responses, passes and aggregate scores |
| `<judge>/api_events.jsonl` | Timestamped calls, usage, retries, transport errors and truncation |
| `<judge>/validation_failures.jsonl` | Invalid raw responses and parse errors, when present |
| Source/prompt snapshots, manifest, environment | Frozen inputs and reproducibility context |
| `run.log` | Progress for each judge and instance |

Different judges may have different successful subsets. The tables show each judge's valid N and an additional common-pair analysis. Compare judges on that shared set when completion differs. Direction agreement is computed from R*-minus-RA score differences; it is not a human preference rate and is not a judge-generated winner. Correlation is unavailable for constant score differences rather than assigned a fake value.

Summarization and statistical resampling are offline. The fixed bootstrap and sign-flip counts and seed are in `config.yaml`. Full text, score failures and unfavorable results are preserved. No API cost or quality estimate is inferred when the provider did not return the required information.

# Minimal Website Evaluation Package

No API configuration or model calls are needed. The default export contains 200 existing EntailmentBank task/explanation pairs, divided into 20 files of 10 tasks.

## Single JSON Alternative

`web_package/entailmentbank_200_judge.json` contains all 200 anonymous tasks plus the scoring instructions in one ordinary JSON file, with no ZIP or JSONL parsing required. Upload this file and request scores for q001-q010 first, then explicitly request subsequent ID ranges. The response should be JSON with a `results` array; the offline importer accepts this format. The data and A/B mapping are identical to the batch package. A single file does not guarantee that a free website can load its entire contents or return all 200 results in one reply.

Rebuild the single JSON without any API call:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.external_judges.web single-json
```

## What to Upload

Download and unpack `web_package/judge_upload.zip`. It contains only:

- `PROMPT.txt`: the instructions and four-dimensional 0-100 rubric.
- `batch_01.jsonl` through `batch_20.jsonl`: task, short anonymous ID, and explanation A/B.

No previous scores, method identities, gold answers/proofs, code, traces, predicates, credentials, or private mappings are included. The explanation text and original task text are preserved verbatim. Each batch has five RA-first and five R*-first records, shuffled with seed 2026. Use the same files for both models.

Do not upload `PRIVATE_mapping.json` or `PRIVATE_manifest.json`. They stay locally and are required to recover the method identities. Uploading them would reveal the blinding.

## Website Workflow

1. Choose the intended model explicitly and record the displayed model/version, website, date, and any reasoning-mode setting. Disable browsing/tools if the site permits it. Do not claim temperature zero if the website does not expose this control.
2. Start a fresh conversation, attach one batch file, and paste all of `PROMPT.txt`. Do not upload all 200 tasks at once or the entire ZIP for one generation.
3. Obtain the actual downloadable JSONL score file. If file download is unavailable, keep the model's exact JSONL output in a local `.jsonl` file. A claim that a file was saved without a working download or score contents is not a result.
4. Check that the file contains 10 task IDs with A/B scores. Store the returned files under separate model directories, retaining original responses. Do not retry or keep outputs based on which method wins.
5. Repeat for all batches, using independent conversations. Do not provide old scores, the mapping, or method identities. Send the identical inputs/instructions to the second model.

The output contract is one JSON object per input task. It has an `id` and `A`/`B`, each containing exactly numeric `clarity`, `completeness`, `coherence`, and `faithfulness`. No Overall, rationale, ranking, or winner is requested. Overall is computed locally.

## Offline Summary

For example, put the two models' downloaded files in `downloads/model_one/` and `downloads/model_two/` under the project root, without instructions or unrelated JSON files in those directories. Then run:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.external_judges.web summarize \
  --responses model_one=downloads/model_one \
  --responses model_two=downloads/model_two
```

Use meaningful model labels, such as the exact displayed model names without spaces. The script accepts JSONL, a single JSON code fence, or JSON arrays; it rejects missing/unknown IDs and invalid scores. Conflicting duplicates are excluded rather than averaged or picked by quality. Identical duplicates are recorded and counted once. Missing results never become 0 or 80 scores.

`web_summary/` contains Markdown/LaTeX tables, full-precision JSON, decoded scores, and CSV. It reports per-model paired N, four dimensions, Overall, paired bootstrap CI/sign-flip p, W/T/L, common-pair sensitivity, agreement, and missing/invalid/conflicting records. Check diagnostics before reporting a 200-pair result. Keep the original returned files and model/version notes for provenance.

## Re-export

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.external_judges.web export
```

Source, seed, rubric, and mapping are frozen. Changed inputs require a new output directory. The export module uses the same source configuration as the API study but does not need either model ID or API key.

## Reporting Scope

This is a website-based external evaluation using ten-task batches and one balanced presentation per task. It differs from the API study's two complementary orders per task. Do not describe it as swapped-order averaging, deterministic temperature-zero API inference, or an authenticated backend-model test. Website system prompts, decoding, file reading, and hidden routing may be uncontrolled. Both models nevertheless receive identical tasks, explanation text, anonymous placements, and rubric. This evaluates the explanations, not their generation cost or execution correctness.

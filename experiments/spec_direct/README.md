# Specification-direct baseline

This post-submission experiment answers one narrow question on the four paper
datasets (EntailmentBank, MuSiQue-4hop, HoVer, ProofWriter): what happens if
we write an explanation directly from the saved, pre-code reasoning
specification? It does not change the original pipeline or its result files.

The generation request contains only the original task and that run's
`code_reasoning_spec` (including its `proposed_answer`). It does not contain
generated code, program answer, AST, trace, predicates, R_A/R_B/R_C/R*,
benchmark answer, or gold reasoning. The frozen R* is used only in evaluation.
The saved specification was originally prompted as an input to code
generation. This is therefore a *specification-direct* baseline, not an
independently prompted natural-language planner. Each dataset's 200 source
IDs are conditional on eligibility in its original run, not a fresh
full-benchmark sample. Upstream call budgets are not equalized. The frozen R* was generated
through the intermediary endpoint recorded in the source run; the new baseline
uses the official API endpoint. The summary records this provider mismatch,
so the comparison is exploratory and must not be presented as a same-provider
causal replication.

Run from the repository root. Export `OPENAI_API_KEY` for the official API.
The config uses `https://api.openai.com/v1` and a cache dedicated to this
experiment; it will not reuse the old intermediary-provider cache.

The unified entry point runs all four datasets sequentially by default, or
one dataset when `--dataset` is given. `--limit` is required to prevent an
accidental large API run. The run name includes the dataset and limit, so a
20-instance test never overwrites a 200-instance result.

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.batch --limit 20 --dry-run
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.batch --limit 20
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.batch --dataset hover --limit 20
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.batch --limit 200 --tag final
```

The first three commands write to `runs/<dataset>_20/`; the tagged run writes
to `runs/<dataset>_200_final/`. Use `--stage generate`, `judge`, `coverage`,
or `summarize` to run one phase for all four or one selected dataset. The
batch runner resumes completed rows by default; `--no-resume` rewrites row
files but does not bypass the LLM cache. It stops if one dataset fails.

To run all four in the background:

```bash
nohup /home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.batch --limit 20 \
  > experiments/spec_direct/batch20.console.log 2>&1 &
tail -f experiments/spec_direct/batch20.console.log
```

The direct per-dataset module remains available for custom run names:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.run --stage validate
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.run --limit 5 --run-name pilot5 --stage all
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.run --limit 200 --run-name entailmentbank_200 --stage all --resume
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.run --dataset musique_4hop --limit 200 --stage all --resume
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.run --dataset hover --limit 200 --stage all --resume
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.run --dataset proofwriter --limit 200 --stage all --resume
```

To run only the three additional datasets, sequentially:

```bash
LIMIT=200 bash experiments/spec_direct/run_other_three.sh
```

That older convenience script now also uses count-specific run names and
therefore does not put `LIMIT=10` results into a `_200` directory.

The default run names are `entailmentbank_200`, `musique_4hop_200`,
`hover_200`, and `proofwriter_200`. A run name is bound to its source dataset;
reusing the same name with a different dataset is rejected. A lower `--limit`
with the same name rewrites that run's result files to the shorter prefix.

The `--resume` flag reuses completed rows only when the generation or
evaluation fingerprint still matches. Failed rows are retried. The LLM cache
is separate from this row-level resume behavior.

For separate stages, use the same `--limit` and `--run-name` every time:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.run --limit 200 --stage generate --resume
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.run --limit 200 --stage judge --resume
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.run --limit 200 --stage coverage --resume
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.spec_direct.run --limit 200 --stage summarize
```

All artifacts are written under `experiments/spec_direct/runs/<run-name>/`:

- `generation.jsonl`: saved specification, proposed answer, direct explanation,
  status, and input fingerprint.
- `judge.jsonl`: anonymized paired R*/Spec scores, order maps, and raw judge
  responses. Malformed responses fail; no default scores are assigned.
- `coverage.jsonl`: paired gold-predicate coverage and previously saved blinded
  importance weights. Invalid coverage responses do not enter statistics.
- `paired_results.jsonl`: joined per-ID quality, coverage, answer diagnostics,
  explanation length, and stage status.
- `summary.json` and `table.md`: means, paired differences, bootstrap intervals,
  sample counts, and answer diagnostics.
- `run.log`, `config.json`, and `token_saturation.jsonl` when applicable.

`prompts.yaml` is the new generation prompt. `evaluation_prompts.yaml` is a
snapshot of the existing judge and coverage rubrics, so subsequent edits to
the main project's prompt file cannot silently change this experiment.

The existing LLM client does not persist complete per-request token usage.
Therefore this experiment reports the procedure's call structure but does
not invent an exact token or price total.

The answer-match diagnostic uses the project's existing dataset-specific
rules: lenient open-answer matching for EntailmentBank and MuSiQue, and
final English verdict matching for HoVer and ProofWriter. These are not
official benchmark metrics; implicit or non-English verdicts may be missed.
`R* - Spec` is paired on rows
where generation, judge, and coverage all completed. The old R* scores are
not copied: R* and Spec-direct are blindly rescored in the same panel. The
judge sees the task and anonymized explanations; the coverage evaluator sees
the benchmark-derived gold predicates, which are evaluation-only.

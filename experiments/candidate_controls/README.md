# Local Revision Controls

This experiment is self-contained under `experiments/candidate_controls/`.
It uses the project's core `src` modules and the frozen main-result file from
`source_results`; no other experiment folder is required. Its client usage
tracking, validators, statistics, judge, table renderer, and evaluation prompt
all live here.

The active prompts implement a restricted, local-revision variant:

1. Generate one task-only answer and explanation with `self_refine_initial`.
2. Apply `R` feedback/revision pairs using `self_refine_feedback` and
   `self_refine_revise`. Each review identifies at most one issue; revisions
   preserve the existing solution unless the feedback directly requests a change.
   `R=0` is supported. Rounds are fixed, with no automatic early stopping.
3. From the same revised solution, make two final calls: one with the
   numeric word-count target of frozen R*, one without a length instruction.
4. Generate the single-call length-targeted direct baseline. Rejudge these three
   new explanations and frozen R* together, anonymously, using the existing
   rubric and shuffled presentations. Save the readable four-row table.

These prompts restrict edits to clarity, consistency, and presentation and
prohibit re-solving the task or finding additional reasoning paths. Report them
as **Local revision**, not an unrestricted Self-Refine replication. The label
is explicit in `search.refinement_label`; the validator's issue limit is
`search.max_feedback_issues` (default 1). Noncompliant lists are rejected and
retried, never truncated to select a preferred issue. There is no specification, candidate pool,
selector, code, predicate set, or evidence-plan stage in the default strategy.
All generation uses the configured backbone and temperature (default zero).
No generation sees benchmark answers/proofs, R* text, or judge scores. Only
the numeric R* word count reaches length-targeted final/direct generation.
Judge prompts are unchanged. Length targets are soft: the summary reports
actual word ratios and counts within 10%, rather than claiming exact matching.

From the project root with an official `OPENAI_API_KEY`, start a 10-instance
pilot with **one command**:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.candidate_controls.run --stage all --refine-rounds 40 --limit 10 --run-name local_revision_10_r40
```

The example uses `runs/local_revision_10_r40/`, separate from all old outputs.
Set `--refine-rounds` (or `search.refine_rounds`) to control revision rounds.
The configuration's default 3 rounds is for a pilot; the example overrides it
to 40. Neither choice is a claim of equal token consumption.
Changing rounds/model/prompts requires a new run name. Remove `--limit 10`
with the same settings/name to extend to all frozen 200 eligible instances.
The limit takes a prefix of source order, not a random sample. Drafts,
feedback, checkpoints, and finals are saved for resume.

An explicit no-issue review (`issues: []`) may omit `feedback` or return it as
an empty string; the parser preserves the actual response without inventing a
critique. Nonempty issues still require nonempty textual feedback, and missing
answers/explanations remain errors. No-issue reviews do not automatically stop
the fixed round count; identical requests can reuse shared cache rather than
consume new API calls. These replays are not independent new model evaluations.

Before any API call, preparation checks all six generation templates and the
judge template for missing placeholders or unescaped JSON braces. The exact
generation and evaluation YAML files are copied to `prompts_snapshot.yaml` and
`evaluation_prompts_snapshot.yaml` in the run directory. Every stage uses those
snapshots, so editing a live prompt cannot silently change later stages of an
already running process. A changed contract or parser requires a new run name;
valid shared-cache entries remain reusable.

Optional individual stages are `prepare`, `search`, `finals`, `direct`, `judge`,
`calibrate`, and `summarize`. `calibrate` and `summarize` make no model calls.
To inspect cost before paying for judge, run search/finals/direct followed by
calibrate. Use identical `--refine-rounds`, `--run-name`, and `--limit`
arguments in each stage.

Old `en_k30_r3`/`en_k40_r3` outputs remain untouched and are not reused as
Self-Refine results. Old candidate generation, selection, and candidate-specific
feedback/revision templates and their CLI mode have been removed. `--k` and
`--strategy` are no longer supported. This cleanup changes code/prompt hashes;
use a new `--run-name` for runs prepared before cleanup. Old results stay intact.

## Shared Cache

All run names now share `experiments/candidate_controls/cache/`, configured by
top-level `cache_dir`. Results/checkpoints and `usage_events.jsonl` still live
in each run folder. A new name creates separate results, but identical model
requests reuse completions from any run; it does not force new sampling.

Cache identity includes prompt, model, temperature, token limit, mock status,
API base URL, reasoning effort, and any historical independent-sample identity.
Changing a prompt/input/parameter or switching providers causes a miss for that
request, not necessarily for every other stage. Identical feedback/revision
requests can hit even in different rounds. Provider routing changes behind the
same URL/model identifier cannot be detected automatically.

Responses and provider-reported usage are stored together in atomic JSON
entries. Per-key file locks serialize identical concurrent requests. Cache-hit
tokens count toward the new run's logical total but add zero actual API tokens;
missing historical usage remains unknown rather than estimated.

Merge old per-run caches without API calls:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.candidate_controls.run --stage merge_cache
```

This imports existing `runs/*/cache/*.txt` plus matching usage logs and provider
identities from manifests. Original caches and results are never removed or
rewritten. Existing shared entries win; on first import, newer legacy cache
files are considered first. Different responses for the same key are preserved
under `cache/conflicts/`, not chosen using quality scores. See
`cache/migration_report.json` for counts. Rerunning merge is safe.

The known pre-upgrade Self-Refine runner can migrate its manifest automatically
when only cache storage changed. Original generation fingerprints are retained
so saved checkpoints remain resumable. Changed scientific inputs still require
a new run name. This upgrade changes no generation or judge prompt.

## Budget

`budget.reference_file` defaults to null. The historical 76,660.6-token
reference in `budget_reference.json` measures an old self-refinement experiment,
not the full R* pipeline. It is not used by default. Without a measured,
comparable reference, token matching is explicitly reported as unverified.
An optional reference must contain positive `combined_generation_target_tokens`
and document its provenance and matching accounting scope. Calibration estimates
rounds from observed feedback/revision costs, not quality scores. No calls are
automatically added to exhaust a budget.

For R rounds, each final path uses `2 + 2R` logical calls. Both final variants
plus direct use `4 + 2R`, counting the initial/refinement prefix once. Judge
calls are excluded from generation budgets. Per-path totals each include the
prefix and must not be summed to measure combined experiment costs.
Total tokens include local-cache equivalents; actual API usage is separate.
Reasoning tokens are a subset of completion usage and are not added again.
Calls and token limits do not guarantee actual consumption. Measure pilot
usage before fixing R for the larger comparison.

## Outputs

`experiments/candidate_controls/runs/<run-name>/` contains the initial draft,
feedback and refinement checkpoints,
both final variants, direct outputs, anonymous judge passes, usage events,
per-instance complete token accounting, `calibration.json`, `summary.json`, and
`results_table.md`. The table is printed automatically when all stages finish.
Each refinement checkpoint records issue count, no-issue status, and exact
answer/explanation string changes. These are diagnostics, not correctness gates:
unchanged, answer-changing, and low-scoring explanations are not discarded.
`refinement_activity.jsonl` and the summary/table footer report no-issue and
unchanged rounds alongside API-response and cache-hit counts.
`validation_errors.jsonl` preserves malformed raw responses, stage, attempt,
and error before cache invalidation. No repair model call or default score is
inserted. `run.log` contains progress and failures. An `all` run with incomplete
joint evaluation preserves partial outputs, prints the table, and exits nonzero;
`summary.json` lists incomplete IDs and per-stage failure counts.
For schema compatibility, final keys retain `Candidate_length_matched` and
`Candidate_unmatched`; displayed labels identify the configured revision variant.
Frozen R* usage remains n/a. Frozen R* came from a historical relay while
new controls use the configured endpoint, so this is not a matched-provider
regeneration study.

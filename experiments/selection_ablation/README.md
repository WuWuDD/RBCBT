# Selection Ablation: Explanation Quality Only

This independent study uses the 200 eligible EntailmentBank instances from
outputs/runsF/5.6luna_juai_setpess/AB3_en200/main_results.jsonl.
It never modifies the source records.

## Three Arms

| Internal name        | Predicate input                                         | New generation |
| -------------------- | ------------------------------------------------------- | -------------- |
| full                 | Saved winner from the complete selection/refinement run  | Plan then write |
| one_pass             | Saved balanced one-shot abstraction c0                   | Plan then write |
| without_refinement   | Best initial candidate using pre-refinement scores/gate  | Plan then write |

All three arms keep the same task, program answer, RA/RB/RC, prompts, model,
decoding, and formatting. Each generates its own new plan and final explanation.
Generation never receives the gold proof, gold answer, old plan, or old R*.

The no-refinement branch uses only the initial candidates and screening scores.
It excludes c4, refinement critiques, and final-evaluation scores. It applies
the saved screening diagnostics with the existing grounding/conflict gate.
The complete branch replays the historical final pool/winner without retrofitting
new diagnostics. Provenance, dependencies, omitted IDs, and selection audits
are preserved. c0 is a semantic abstraction, not a literal subset of raw strings.

This is a frozen-upstream, matched-downstream selection ablation, not a fresh
end-to-end experiment or matched-budget baseline. Upstream candidates and
evaluator scores are historical; every downstream explanation is regenerated.

## Scope

Only **Explanation Quality** is evaluated: clarity, completeness, coherence,
faithfulness, and their arithmetic mean Overall, all on a 0-100 scale.
Three anonymized explanations are jointly judged in three deterministic
shuffled presentations by default. Invalid judgments are retried or marked
failed, never assigned default scores.

There are **no coverage calls, gold-importance requirements, or downstream-usage
summaries**. Internal request/usage logs remain diagnostic records for the shared
cache; they are not experiment metrics. Existing legacy coverage files are
preserved but ignored.

## Configuration

Edit config.yaml for the model, endpoint, decoding and judge settings.
Defaults use https://api.openai.com/v1 and the OPENAI_API_KEY environment
variable. Use a model available to your account; no API key belongs in YAML.

prompts.yaml contains the plan, final-write and explanation-judge templates,
copied from the main project's prompts when this study was created. Every arm
uses exactly these same instructions. Changing the main prompt file later
does not silently change this study.

## Run

From the project root, first test 10 instances:

~~~bash
cd "/home/huadong/ICRAG-EXP/Code-Derived Predicates"

/home/huadong/ICRAG-EXP/.conda/bin/python -u \
  -m experiments.selection_ablation.run \
  --stage all --limit 10 --run-name en200_selection
~~~

Extend the same run to 200 in the background:

~~~bash
LIMIT=200 RUN_NAME=en200_selection \
  bash experiments/selection_ablation/run_background.sh
~~~

Monitor:

~~~bash
tail -F experiments/selection_ablation/background_logs/en200_selection.log
~~~

The background script uses nohup and guards duplicate launches. Python also
locks the output folder and writes run.log. Stop the displayed PID with kill.
Repeating the command resumes completed plans, explanations and judge passes
automatically; no --resume flag is needed.

## Separate Stages

~~~bash
# Validate the full source without API calls
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.selection_ablation.run \
  --stage prepare --limit 10 --run-name en200_selection

# Generate all three arms, without evaluation
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.selection_ablation.run \
  --stage generate --limit 200 --run-name en200_selection

# Generate only one arm; joint judging still requires all three
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.selection_ablation.run \
  --stage generate --methods one_pass --limit 200 --run-name en200_selection

# Explanation quality judging only
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.selection_ablation.run \
  --stage judge --limit 200 --run-name en200_selection

# Rebuild aligned tables without API calls
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.selection_ablation.run \
  --stage summarize --limit 200 --run-name en200_selection
~~~

--stage all runs generation, explanation judging and summarization only.
--limit controls the requested prefix; the manifest always freezes the entire
200-instance source. Expanding 10 to 200 does not invalidate completed work.

## Results

Everything is under experiments/selection_ablation/runs/<run-name>/.

- results_table.md: column-padded Markdown, readable both as plain text and
  rendered Markdown. Numeric columns are right-aligned.
- results_table.tex: quality and paired Overall tables.
- summary.json: all scores, paired statistics, included IDs and failed stages.
- per_instance.jsonl / per_instance.csv: aligned per-instance quality scores.
- paired_comparisons.csv: all four dimensions and Overall for all three pairs.
- generation_full.jsonl / generation_one_pass.jsonl /
  generation_without_refinement.jsonl: new plans, explanations, prompts,
  responses, candidate IDs, errors and checkpoints.
- joint_judge.jsonl: anonymous mappings, per-pass responses and scores.
- selected_sets.jsonl: exact predicate graphs and selection audits.
- source_snapshot.jsonl: original full source records, unchanged.
- manifest.json / source_audit.json / prompts.yaml: frozen inputs and snapshots.
- requests.jsonl / usage.jsonl: diagnostic request/cache logs only.

The main table contains just Method, N, the four quality scores and Overall.
A second compact table reports paired Overall deltas, 95% CIs, p and W/T/L.
All rows use the same three-arm cohort with complete generation and judgment;
no score or answer-correctness thresholds are used. Incomplete IDs remain
explicitly listed. No explanation or score is filled in.

Confidence intervals use paired instance-level percentile bootstrap (2,000
samples). Two-sided paired sign-flip tests use 5,000 draws with plus-one
correction. Seed: 2026. Each comparison resets the Python RNG to this seed,
then performs bootstrap followed by sign flips. P-values are unadjusted.
All dimension-level comparisons are saved, not just favorable ones.

## Reuse and Compatibility

Matching completed stages are retained. The module-specific shared cache can
reuse matching requests across run names and includes endpoint, model, prompt,
temperature, token limit and reasoning effort in its keys. Identical inputs
across arms may legitimately share a deterministic response; these are not
independent repeated samples. No main-experiment caches are imported.

Changing generation/judge settings, prompts, model, source or implementation
normally requires a new run name. The one supported compatibility migration
removes the initial version's coverage/usage-reporting scope while verifying
unchanged source, selected graphs, generation/judge templates, model/decoding,
judge settings and shared implementation. The original manifest is backed up
as manifest_before_quality_only.json; quality_only_migration.json records the
checks. Existing generation/judge artifacts and cache entries are not modified.
Old coverage data is neither deleted nor re-evaluated.

## Tests

~~~bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m pytest \
  experiments/selection_ablation/test_run.py -q
~~~

Tests use fake clients. No paid API calls are needed for tests or preparation.

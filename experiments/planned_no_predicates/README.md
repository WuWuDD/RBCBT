# No predicates, with planning

This additional ablation does not change any original pipeline or result file.
It adds `minus_P_ess_with_plan`: task + program answer + frozen RA/RB/RC,
one evidence-plan call, then one final-explanation call. It never reads the
Full condition's plan into generation and does not supply predicates, code,
trace, benchmark answer, or gold reasoning to either call. RB and RC still
derive from code, so this is not a code-free baseline.

The original `minus_P_ess` remains the one-call, no-plan condition, but it is
not evaluated here. Only frozen Full and the new explanation are
jointly scored as two anonymous candidates, with three reproducible shuffled
presentations by default. Four criterion scores are averaged across passes;
Overall is their arithmetic mean computed outside the model. No winner,
rationale, coverage call, or additional predicate-selection baseline is requested.
Invalid/failed responses never receive default scores or fallback explanations.

## Run

Run from the project root, with `OPENAI_API_KEY` already exported:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.planned_no_predicates.run --stage all --limit 10
```

Expand the same run to all 200 frozen eligible IDs:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.planned_no_predicates.run --stage all
```

Generation only: `--stage generate`. Judge only: `--stage judge`.
Offline checks/report: `--stage prepare` or `--stage summarize`.
Use `--run-name NAME` for a separate experiment. The default is
`en200_plan_vs_full`. The previous eight-condition run directory is left unchanged.
Completed steps resume automatically; a saved plan
survives final-generation failure, and completed judge passes survive a later
judge failure. Failed steps retry on rerun. Expanding a limit retains previous
records; reducing a limit does not erase records outside that limit.

## Settings And Outputs

`config.yaml` selects the frozen main result file (default `AB3_en200`),
model, endpoint, retries, judge repeats, and output root. The new generation
instructions are in `prompts.yaml`. The judge uses only `llm_judge` from the
configured evaluation prompt file. Source files, prompt text, and scientific
settings are fingerprinted. Changing them requires a new run name; changing
only `--limit` or `--stage` does not.

The planner parser accepts both the current `summary` + `useful_points`
outline and the older `global_strategy` + `ordered_steps` structured plan.
The selected format is validated and forwarded unchanged to the final prompt;
no missing provenance, step IDs, or dependencies are fabricated. If editing
prompts again, keep one of these output schemas or update the parser as well.

Under `runs/en200_plan_vs_full/`:

- `source_snapshot.json`: ID-aligned tasks, program answers, RA/RB/RC, and
  frozen Full from the main result's `R_star` field. No generated gold annotations.
- `manifest.json`, `generation_prompts.yaml`, `evaluation_prompt.json`:
  source hashes, settings, and exact prompt snapshots.
- `generation.jsonl`: plan and final, actual prompts/responses, failures.
- `joint_judge.jsonl`: each shuffled anonymous mapping, prompt, raw response,
  validated dimension scores, and means.
- `summary.json`, `results_table.md`: a shared-instance table for the two
  conditions, including delta against Full and Full's W/T/L against each row.
- `run.log`, `cache/`, `token_saturation.jsonl` (if truncation occurs).

All displayed scores are newly judged together, not combined with historical
scores. Summary N is the number with complete generation and every valid judge
pass; it also reports requested N and generation-complete N. Answers are not
checked against gold for inclusion. Main source IDs must already be marked
eligible and have successful execution; missing required task/draft/Full fields
cause an explicit preparation error rather than silent sample replacement.

## Interpretation

The default uses the official endpoint, while the frozen explanations were
generated through a historical relay. This incremental comparison controls the
shared upstream artifacts and joint judging, not historical model/provider or
exact prompt equivalence. The current outline prompt additionally permits
summarizing or omitting intermediate steps; older versions used source-linked
ordered steps. These instruction changes go beyond merely removing P_ess.
The writer removes predicate-accounting requirements. Therefore report the
actual prompt version as **no predicates with planning**, not an identical-prompt
causal isolation of the predicate input.
No preexisting results are overwritten, and no new result is presumed favorable.

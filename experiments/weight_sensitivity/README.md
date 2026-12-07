# Predicate-Selection Weight Sensitivity

## Purpose and Scope

This independent, **offline** reviewer experiment checks how the selected predicate set changes when the five utility weights change. It reads already saved candidate sets, five-dimensional evaluator scores, screening summaries, and gate pools. It makes **zero API calls** and never changes the main pipeline, prompts, original results, or manuscript.

It is a **fixed-candidate-pool, frozen-score sensitivity analysis**, not a full-pipeline ablation. A different weight can change the two candidates sent to refinement. The experiment records this explicitly, but does not invent the refined candidate that a new run would have produced. It also does not reuse old explanation quality or gold-coverage scores for a new predicate set.

## Source and Inclusion

Default source: `outputs/runsF/5.6luna_juai_setpess/AB3_en200/main_results.jsonl`.

The source contains 200 eligible instances plus one source-marked ineligible record. Only the pre-existing `statistics_eligible: true` cohort is used. There is no new selection by answer correctness, explanation quality, gold overlap, or sensitivity outcome. Every eligible artifact must pass validation; failures abort the analysis instead of silently reducing N. `--limit` is an explicitly labeled debug prefix, not random sampling or a substitute for the 200-instance report.

Checks include: unique instance IDs, successful execution, complete optimizer, original weights, all candidate scores and counts, provenance subset/partition, semantic graph dependency IDs, saved candidate order and gate pool, utility reproduction, exact selected Pess identity, and exact replay of final winner AND ordered refinement inputs.

Historical gate pools are authoritative. Do not infer missing historical `selection_gate_protocol` labels or rebuild the gate with later code. Stable rank order is: six-decimal weighted utility; sufficiency; connectivity; importance; non-redundancy; conciseness; smaller predicate count; saved ordering. Screening additionally uses the original provenance-signature distinctness rule. Original-weight replay must reproduce **every** source selection before sensitivity analysis runs.

## Weight Settings

Dimension order is importance / sufficiency / connectivity / non-redundancy / conciseness. Profiles are configured in `config.yaml`, independent of the production model configurations:

| Profile | Weights |
| --- | --- |
| Original | .20 / .25 / .25 / .15 / .15 |
| Equal | .20 / .20 / .20 / .20 / .20 |
| Reasoning-chain emphasis | .20 / .30 / .30 / .10 / .10 |
| Redundancy/conciseness emphasis | .15 / .20 / .20 / .20 / .25 |

Additional tests:

- Ten one-factor settings: multiply one original weight by .75 or 1.25, then normalize all weights.
- Twenty-one fixed interpolation points between reasoning-first and compression-first profiles.
- Local random tests: 2,000 weight vectors per relative radius .10, .25, .50. Multiply each original weight independently by U(1-r,1+r), then normalize. This is not uniform sampling from a metric ball.
- Global stress test: 5,000 vectors from Dirichlet(1,1,1,1,1); these broad weights are not assumed to be reasonable deployment preferences.
- Two-dimensional grid: importance fixed at .20; reasoning mass divided equally between sufficiency and connectivity; vary reasoning mass and conciseness, with the remainder assigned to non-redundancy. Invalid negative-weight cells are omitted.

All settings and draws are retained, favorable or unfavorable. These are diagnostic settings, not a hyperparameter search over test-set gold scores. The module does not establish how the original authors chose their weights; that methodological rationale must be stated separately and truthfully.

## Metrics and Statistics

- Winner change: selected candidate ID differs from the original winner.
- Source-ID Jaccard: overlap of selected `P_raw` provenance ID sets. Different candidate IDs can share the same source set.
- Exact semantic-graph identity: exact content, type, provenance, and dependency-provenance identity, ignoring local `e0001` numbering. This is **not** semantic equivalence or an LLM match.
- Selected predicate count and its paired difference from the original selection.
- Two explicitly different macro-averaged size ratios: selected semantic predicates / complete saved raw records, and selected semantic predicates / prepared selector-input records. Strict non-reused provenance in this experiment implies the selected count does not exceed the prepared count. Do not interchange the denominators.
- Ordered refinement-input changes AND unordered pair changes; changing the ordered inputs requires regeneration for a full-pipeline claim.
- Gate-pool sizes, singleton pools, baseline dominance of alternatives, criterion-score distributions, and utility ties. These diagnose trivial stability or saturated internal scores.
- Pairwise source overlap among candidates in the historical pool. High overlap after changing weights can partly reflect candidate similarity already present before reweighting; it is not automatically evidence of optimizer robustness.

Named-setting intervals use 2,000 percentile instance-bootstrap samples, seed 2026 (NumPy PCG64), sharing the same resampled IDs across settings. Predicate-count differences are paired. Random-weight sampling uses a separate stream, seed+1. Random-test P05/P95 describe weight-vector variability, **not confidence intervals**. No p-values are used for internal utility or robustness. No claim about new final explanations follows from stable selections alone.

## Run

From the project root:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.weight_sensitivity.run
```

Default: all 200 eligible instances, all stress tests, all reports, and a ZIP evidence bundle. No API key is required. Dependencies are NumPy and the already used PyYAML; no matplotlib or rendering service is required.

Audit only:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.weight_sensitivity.run --stage audit
```

Debug with a separate name:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m experiments.weight_sensitivity.run --limit 10 --run-name en10_weights_debug
```

Background:

```bash
bash experiments/weight_sensitivity/run_background.sh
```

The script accepts `RUN_NAME`, optional `LIMIT`, `LOG_DIR`, and `PYTHON_BIN`. Its Python entry point takes an exclusive lock on the run directory. Identical reruns regenerate offline results without API costs. Changes to source, settings, or code require a new `--run-name`; existing source results are never overwritten. An audit-only run can be continued with `--stage all` under the same name.

## Outputs

Default folder: `experiments/weight_sensitivity/runs/en200_weights/`.

| File | Contents |
| --- | --- |
| `tables.md` / `tables.tex` | Readable tables and paper-ready LaTeX, with scope caveats |
| `summary.json` | Full cohort, setting, interval, random, and diagnostic summaries |
| `input_audit.json` | Source hash, exclusions, artifact failures, and baseline replay audit |
| `manifest.json` / `environment.json` | Effective settings, implementation hashes, package versions |
| `config_snapshot.yaml` | Exact configuration used |
| `source_snapshot.jsonl` | Complete normalized replay inputs, including every stored candidate and score; no gold data |
| `candidate_scores.csv` | All five-dimensional final evaluator scores and gate membership |
| `candidate_pairwise_overlap.csv` | Original within-pool candidate similarity, to contextualize high source retention |
| `pool_diagnostics.csv` | Per-instance selection-pool diagnostics |
| `per_instance.jsonl` / `.csv` | Every named-setting decision, added/removed source IDs, size ratios, refinement changes |
| `changed_cases.jsonl` | All changed main-profile cases, with both original and selected predicate sets |
| `profiles.csv` | Exact setting vectors and all metric means/intervals |
| `profile_pairwise_overlap.csv` | Source-overlap comparisons between all primary profile pairs |
| `random_weights.csv` | Every sampled vector and its aggregate metrics |
| `random_per_instance.jsonl` | Per-instance selection frequencies in each random family |
| `weight_grid.csv` | Full two-dimensional grid and metrics |
| `figures/*.svg` | Four editable, self-contained scientific figures |
| `reproduction/` | Module code, default configuration and README copies |
| `run.log` | Progress and completion summary |
| `report_excerpt.tex` | Data-driven, manuscript-ready paragraph with the fixed-pool caveat; the manuscript itself is never edited |

Evidence ZIP: `experiments/weight_sensitivity/runs/en200_weights_bundle.zip`. It contains the report, replay snapshots, raw draw tables, figures, code, and configuration, without API keys or model caches. The snapshots are normalized audit inputs, not fabricated new experiment instances or new explanation outputs. To rerun the entry point use the original source and matching configuration; snapshots separately expose the entire fixed candidate/score analysis to inspection.

## Reporting Boundaries

A legitimate conclusion is about **selection sensitivity within the recorded pool**, e.g. how often choices change and how much source content is retained. Do not write that this experiment demonstrates stable Overall, F1, weighted coverage, independent grounding correctness, or full-pipeline robustness. If the fixed-pool choices or refinement inputs change substantially, report that result and consider a separate, clearly labeled regeneration study on a fixed development cohort.

# Code-Derived Predicates

A modular Python research prototype for generating reasoning explanations through code-derived predicates.

## Pipeline

```text
task T
  -> generate a task-grounded reasoning specification
  -> compile it into executable Python code C
  -> execute C and collect trace tau(C)
  -> extract AST predicates and execution predicates as P_raw
  -> backward-slice P_raw from answer
  -> merge AST derivations with observed runtime values
  -> distill a semantic proof graph P_ess
  -> generate RA, RB, and RC
  -> build and validate a topological evidence plan from P_ess + RA/RB/RC
  -> generate and core-claim-audit final explanation Rstar
  -> evaluate predicate quality and explanation quality
```

## Setup

```bash
cd "Code-Derived Predicates"
pip install -r requirements.txt
```

Python 3.10+ is required. No GPU is required.

For real API calls, export an OpenAI-compatible key:

```bash
export OPENAI_API_KEY="..."
```

Set provider/model details in `configs/default.yaml` or a copied config file.

## Main Run

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m src.main   --config configs/default.yaml   --dataset entailmentbank   --limit 100   --experiment main   --run-name entailmentbank_main_100
```

Outputs are written under `outputs/runs/<run-name>/`, including:

```text
results.jsonl
summary.json
paper_summary.json
paper_tables.md
run.log
```

## Stage Reruns

Existing runs can be partially regenerated:

```bash
python -m src.main --config configs/default.yaml --dataset entailmentbank --run-name <run> --stage pess
python -m src.main --config configs/default.yaml --dataset entailmentbank --run-name <run> --stage rstar
python -m src.main --config configs/default.yaml --dataset entailmentbank --run-name <run> --stage judge_all
python -m src.main --config configs/default.yaml --dataset entailmentbank --run-name <run> --stage gold_coverage
python -m src.main --config configs/default.yaml --dataset entailmentbank --run-name <run> --stage ablation
```

After rerunning `pess`, rerun `rstar` before any judge or coverage stage. The Pess stage invalidates downstream artifacts so old Rstar results cannot be mixed with a new semantic proof graph.

Code generation, execution, Pess distillation, and Rstar validation failures are retained in `results.jsonl` as diagnostics but are excluded from aggregate statistics. Production Pess failures do not fall back to rule-generated predicates.

`--resume` skips ids already present in `results.jsonl`. LLM calls also use local cache from `llm.cache_dir`.

## Ablation

The one-command ablation stage regenerates every condition, runs the anonymous
unified judge, evaluates raw and weighted gold-predicate coverage, and writes
combined paper tables:

```bash
python -m src.main --config <config> --dataset <dataset> --run-name <run> --stage ablation
```

The same work can be rerun separately:

```bash
python -m src.main --config <config> --dataset <dataset> --run-name <run> --stage ablation_generate
python -m src.main --config <config> --dataset <dataset> --run-name <run> --stage judge_unified
python -m src.main --config <config> --dataset <dataset> --run-name <run> --stage ablation_coverage
```

Conditions:

```text
Rstar_complete
minus_P_ess
minus_R_A
minus_R_B
minus_R_C
P_ess_only
P_raw_instead_of_P_ess
```

`minus_P_ess` skips evidence planning and uses one direct final-generation
call over RA/RB/RC. `P_raw_instead_of_P_ess` keeps the standard two-stage
generation and changes only the predicate input.

Primary outputs:

```text
ablation_generate.jsonl
unified_judge.jsonl
ablation_coverage.jsonl
ablation_summary.json
paper_tables_unified_judge.md
ablation_coverage_tables.md
paper_tables_ablation.md
```

Rebuild the unified-judge JSON summary and Markdown table from an existing
`unified_judge.jsonl` without making any LLM calls:

```bash
python scripts/rebuild_unified_judge_summary.py \
  --run-dir outputs/runsF/5.6luna_juai_setpess/AB2_en200
```

Use `--bootstrap-samples` or `--seed` to override the stored defaults. The
ablation table reports condition-minus-Full deltas, paired bootstrap 95% CIs,
and Full win/tie/loss counts.

## Prompts

Edit `configs/prompts.yaml` for the default pipeline. `pfolio` and
`pfolio_hard` automatically use `configs/prompt_pfo.yaml`; set
`prompt_path` in a run config to override this selection explicitly. Active templates are:

```text
code_generation
code_reasoning_spec
R_A_direct_explanation
R_B_code_explanation
R_C_ast_backtranslation
predicate_distillation
R_star_evidence_plan
R_star_final
R_star_final_without_P_ess
llm_judge
gold_predicate_normalization
predicate_match_sets_batch
```

### Optional set-level P_ess optimization

The default configuration keeps the original one-shot predicate distillation.
`configs/5.6luna_set_level_pess.yaml` enables the optional
`set_level_best_of_k` strategy and overlays only the templates in
`configs/prompts_pess_set_level.yaml`; all code-generation, explanation,
and evaluation prompts remain unchanged.

The optional strategy retains the one-shot output, generates three additional
complete candidate sets, evaluates all initial sets in three independently
shuffled calls, refines the two highest-scoring distinct sets, and performs one
final joint evaluation over all initial and refined candidates. The five
dimension scores are combined deterministically in Python using fixed config
weights. This uses nine normal P_ess calls per instance, eight more than the
one-shot baseline.

Run it as a separate experiment:

```bash
/home/huadong/ICRAG-EXP/.conda/bin/python -m src.main \
  --config configs/5.6luna_set_level_pess.yaml \
  --dataset entailmentbank_hard \
  --limit 10 \
  --experiment main \
  --run-name entailmentbank_set_level_pess_10
```

For a run that already contains `P_raw`, use the same set-level config with
`--stage pess`, then rerun `--stage rstar` and the desired evaluation stages.
`Pess.jsonl` and `results.jsonl` store `predicate_distillation_artifacts`,
including every candidate set, screening scores and critiques, refinement
inputs, final scores, and the selected candidate id.

To regenerate only `P_ess` for the currently statistically eligible rows while
intentionally preserving all downstream fields, use `--stage pess_sync`. This
synchronizes only `essential_predicates` and
`predicate_distillation_artifacts` across `Pess.jsonl`, `main_results.jsonl`,
and `results.jsonl`. It does not update `R_star`, judge, coverage, ablation,
summary, table, or config artifacts, so those downstream values continue to
describe the previous `P_ess`.

## Datasets

Normalized JSONL files live under `data/raw/` and are configured in `configs/datasets.yaml`:

```text
entailmentbank.jsonl
entailmentbank_hard.jsonl
proofwriter.jsonl
proofwriter_hard.jsonl
prontoqa.jsonl
pfolio.jsonl
pfolio_hard.jsonl
meqa.jsonl
r4c_hard.jsonl
2wiki_evidence_hard.jsonl
boardgameqa_depth4_hard.jsonl
clutrr_8to10_hard.jsonl
finqa_hard.jsonl
hover_4hop_hard.jsonl
feverous_hybrid_hard.jsonl
```

For EntailmentBank, P_gold is derived from dataset `full_text_proof` during preprocessing.
For ProofWriter, P_gold is built mechanically from the facts and rule applications
referenced by the official target proof, followed by the benchmark answer. The fixed
1,000-instance `proofwriter_hard` subset is ranked only by official proof complexity:
rule-application count, canonical P_gold count, and unique proof-reference count.
P-FOLIO proof rows are first aligned to the public official FOLIO premises, claim, and
label; rows with ambiguous task alignment or unresolved proof references are excluded.
The fixed 100-instance `pfolio_hard` subset is selected without model outputs: at most
one claim is retained per story/premise group, then rows are ranked by canonical P_gold
count, official proof-step count, and source order.

```bash
python scripts/build_datasets.py --dataset pfolio_hard
python -m src.main --config configs/5.6luna.yaml --dataset pfolio_hard --limit 100 --experiment main --run-name pfolio_hard_100_5.6luna
```

### MultiHiertt and MuSiQue 4-hop

The new dataset names are:

- `multihiertt`: all 1,044 official development examples.
- `multihiertt_hard`: a fixed 100-example subset selected only from official
  annotations. Candidates require at least three program operations and four gold
  evidence items, then are ranked by canonical P_gold count, program length, and
  evidence count.
- `musique_4hop`: all 1,580 answerable four-hop examples from the official train
  and development files, merged in deterministic order and deduplicated by source ID.

Official source files are expected at:

```text
data/raw/multihiertt_source/dev.json
data/raw/musique_source/musique_ans_v1.0_train.jsonl
data/raw/musique_source/musique_ans_v1.0_dev.jsonl
```

MultiHiertt comes from the
[official author release](https://github.com/psunlpgroup/MultiHiertt). Its prompt-side
task contains all public paragraphs and table-cell descriptions plus the question;
the gold answer, evidence selection, and program are excluded. P_gold contains unique
official text/table evidence predicates and deterministically executed official
program operations. Program references must resolve backward, and the final computed
value is checked against the dataset answer. Span-selection rows use the official
answer as their final predicate.

MuSiQue comes from the
[official release](https://github.com/StonyBrookNLP/musique). Its prompt-side task
contains all twenty public paragraphs and the composed question; support labels,
the decomposition, and answers are excluded. P_gold contains one official supporting
evidence predicate and one resolved decomposition inference for each of the four
hops. Dependency edges remain metadata and do not inflate predicate counts. The
fourth decomposition answer must match the dataset answer.

```bash
python scripts/build_datasets.py --dataset multihiertt
python scripts/build_datasets.py --dataset multihiertt_hard
python scripts/build_datasets.py --dataset musique_4hop

python -m src.main --config configs/5.6luna.yaml --dataset multihiertt_hard --limit 100 --experiment main --run-name multihiertt_hard_100_5.6luna
python -m src.main --config configs/5.6luna.yaml --dataset musique_4hop --limit 100 --experiment main --run-name musique_4hop_100_5.6luna
```

### CLUTRR 8-10 Hop Hard and FinQA Hard

- `clutrr_8to10_hard`: 100 official systematic-generalization test examples,
  interleaved as 34 ten-hop, 33 nine-hop, and 33 eight-hop instances.
- `finqa_hard`: 650 examples selected from the merged labeled train, development,
  and public-test splits. Every selected gold program has at least three operations.

Official source files are stored at:

```text
data/raw/clutrr_source/1.8_test.csv
data/raw/clutrr_source/1.9_test.csv
data/raw/clutrr_source/1.10_test.csv
data/raw/finqa_source/train.json
data/raw/finqa_source/dev.json
data/raw/finqa_source/test.json
```

CLUTRR comes from the [official release](https://github.com/facebookresearch/clutrr).
The prompt contains only the family story and relation query. P_gold is built
mechanically from the target-relevant leaves and relation compositions in the
official `proof_state`; target labels and proof structures are never shown to generation.

FinQA comes from the [official release](https://github.com/czyssrs/FinQA). The prompt
contains the full public report text, table, and question. P_gold contains official
`gold_inds` evidence and the ordered gold-program operations. Hard selection uses only
gold annotation structure, and every retained program is executed against the table
and checked against the official `exe_ans`. Both datasets use `configs/prompts.yaml`.

```bash
python scripts/build_datasets.py --dataset clutrr_8to10_hard
python scripts/build_datasets.py --dataset finqa_hard

python -m src.main --config configs/5.6luna.yaml --dataset clutrr_8to10_hard --limit 100 --experiment main --run-name clutrr_8to10_hard_100_5.6luna
python -m src.main --config configs/5.6luna.yaml --dataset finqa_hard --limit 500 --experiment main --run-name finqa_hard_500_5.6luna
```

### R4C Hard and 2Wiki Evidence Hard

The proof-heavy dataset names are:

- `r4c_hard`: 100 HotpotQA hard questions annotated by R4C, containing 95
  bridge and 5 comparison questions. Every question has three independent
  human derivations; the selected derivation has at least four steps and the
  resulting canonical P_gold has at least eight predicates.
- `2wiki_evidence_hard`: 100 bridge-comparison questions from the official
  2WikiMultiHopQA development split. Every row has at least four supporting
  facts and four evidence triples.

Official source files are expected at:

```text
data/raw/r4c_source/train_derivations.json
data/raw/r4c_source/dev_derivations.json
data/raw/r4c_source/hotpot_distractor_train_0000.parquet
data/raw/r4c_source/hotpot_distractor_train_0001.parquet
data/raw/r4c_source/hotpot_distractor_validation_0000.parquet
data/raw/2wiki_source/dev.json
```

R4C comes from the [official R4C release](https://github.com/naoya-i/r4c).
Its prompt contains all HotpotQA distractor documents plus the question, but no
support labels, derivation, or answer. One human reference is selected
deterministically as the annotation medoid among references with at least four
steps. P_gold contains its linked official supporting sentences, the human
relation triples, and the official final answer. The fixed subset uses no model
outputs and has 9.23 canonical gold predicates per question on average.

2WikiMultiHopQA comes from the
[official 2WikiMultiHopQA release](https://github.com/Alab-NII/2wikimultihop).
Its prompt contains every public context document plus the question, but no
support labels, evidence triples, or answer. P_gold contains the official
supporting sentences, ordered evidence triples, and final answer. Rows with
unresolvable official supporting-fact indices are excluded rather than repaired.
Selection is deterministic, relation-signature-diversified, and blind to model
outputs. The subset has 9.97 canonical gold predicates per question on average.

```bash
python scripts/build_datasets.py --dataset r4c_hard
python scripts/build_datasets.py --dataset 2wiki_evidence_hard

python -m src.main --config configs/5.6luna.yaml --dataset r4c_hard --limit 100 --experiment main --run-name r4c_hard_100_5.6luna
python -m src.main --config configs/5.6luna.yaml --dataset 2wiki_evidence_hard --limit 100 --experiment main --run-name 2wiki_evidence_hard_100_5.6luna
```

Both datasets use `configs/prompts.yaml`.

### BoardgameQA Depth-4 Hard

`boardgameqa_depth4_hard` is a fixed 100-example subset of the official
BoardgameQA depth-4 release. It contains 50 `proved` and 50 `disproved`
instances in alternating order; `unknown` rows are excluded. Every selected
target proof has at least four inference steps, at least one Type-2 rule
conflict, and at least eight canonical gold predicates. Hard selection is
deterministic and uses only official proof structure, never model outputs.

Official source files are expected at:

```text
data/raw/boardgameqa_source/BoardgameQA-Main-depth4/train.json
data/raw/boardgameqa_source/BoardgameQA-Main-depth4/valid.json
data/raw/boardgameqa_source/BoardgameQA-Main-depth4/test.json
```

The official depth-4 archive is available from the
[BoardgameQA paper release](https://storage.googleapis.com/gresearch/BoardgameQA/depth4.zip),
and the dataset is described in the
[NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/7adce80e86aa841490e6307109094de5-Paper-Datasets_and_Benchmarks.pdf).
The prompt contains only public facts, rules, rule preferences, and the query.
The label, answer, and proof are excluded. The builder parses the official proof
mechanically, backtraces from its final inference to discard unrelated derivable
branches, and constructs P_gold from the remaining premises, rule conclusions,
preference-resolution decisions, and final answer. The resulting hard-100 has
8.07 target inference steps and 16.36 canonical gold predicates per question on
average.

```bash
python scripts/build_datasets.py --dataset boardgameqa_depth4_hard

python -m src.main \
  --config configs/5.6luna.yaml \
  --dataset boardgameqa_depth4_hard \
  --limit 100 \
  --experiment main \
  --run-name boardgameqa_depth4_hard_100_5.6luna
```

This dataset uses `configs/prompts.yaml`.

### CLadder Rung 3 and MATH Level 3-4

The additional dataset names are:

- `cladder_rung3`: all 3,982 Rung-3 examples from the official CLadder q-hard split.
- `cladder_rung3_hard`: 100 examples balanced across ETT, NDE, NIE, and
  deterministic counterfactual queries (25 each), with one question per causal model.
- `math_level34`: all 2,345 Level-3/4 examples from the official MATH test split.
- `math_level34_hard`: 100 examples balanced by level and subject, selected by
  official-solution predicate count and then solution length.

Official source files are expected at either of these layouts:

```text
data/raw/cladder_source/cladder-v1-q-hard.json
data/raw/math_source/math_test_level34.jsonl
# or the extracted official MATH layout:
data/raw/math_source/test/<subject>/*.json
```

CLadder comes from the [official CLadder release](https://github.com/causalNLP/cladder).
The prompt contains only `given_info`, the causal question, and the Yes/No task.
`P_gold` is built mechanically from the official seven-part structured reasoning trace;
the trace and gold answer are never exposed to generation. The hard subset has a mean
of 19.50 canonical gold predicates.

MATH uses the [official MATH dataset](https://github.com/hendrycks/math). The prompt
contains only the problem. `P_gold` is mechanically segmented from the official
step-by-step solution after removing LaTeX presentation-only commands; the final
balanced `\\boxed{...}` or `\\fbox{...}` value is the gold answer. The hard subset
contains 50 Level-3 and 50 Level-4 problems across all seven subjects, with a mean of
16.09 canonical gold predicates.

```bash
python scripts/build_datasets.py --dataset cladder_rung3
python scripts/build_datasets.py --dataset cladder_rung3_hard
python scripts/build_datasets.py --dataset math_level34
python scripts/build_datasets.py --dataset math_level34_hard

python -m src.main --config configs/5.6luna.yaml --dataset cladder_rung3_hard --limit 100 --experiment main --run-name cladder_rung3_hard_100_5.6luna
python -m src.main --config configs/5.6luna.yaml --dataset math_level34_hard --limit 100 --experiment main --run-name math_level34_hard_100_5.6luna
```

Both datasets use `configs/prompts.yaml` unless `prompt_path` is explicitly overridden.

## Tests

```bash
pytest
```

### BREAK-DROP QDMR Hard

`break_drop_hard` contains 500 DROP reading-comprehension questions aligned to
official BREAK QDMR decompositions. The prompt contains only the DROP passage and
question. The answer, QDMR steps, operators, and references remain evaluation-only.
P_gold contains every ordered QDMR step plus one final DROP answer predicate.

Candidates require at least six valid backward-referencing QDMR steps and at least
one aggregation, arithmetic, comparison, comparative, or superlative operation.
Rows with duplicate decomposition steps are excluded. The remaining candidates are
ranked by QDMR length, advanced-operation count, operator diversity, and decomposition
length; the first 500 form the fixed subset.

Official source files are expected at:

```text
data/raw/break_drop_source/break/train.csv
data/raw/break_drop_source/break/dev.csv
data/raw/break_drop_source/drop/drop_dataset_train.json
data/raw/break_drop_source/drop/drop_dataset_dev.json
```

```bash
python scripts/build_datasets.py --dataset break_drop_hard
python -m src.main --config configs/5.6luna.yaml --dataset break_drop_hard --limit 100 --experiment main --run-name break_drop_hard_100_5.6luna
```

### HoVer 4-hop Hard and FEVEROUS Hybrid Hard

`hover_4hop_hard` contains 500 unique-source, four-hop HoVer claims ranked by
the number of official supporting facts. Each task contains the four support
documents mixed with up to six official TF-IDF distractor documents. P_gold is
constructed only from the official supporting sentence indices and verdict.

`feverous_hybrid_hard` contains 500 FEVEROUS development claims whose selected
official evidence set contains both Wikipedia sentences and table cells and at
least six evidence units. NOT ENOUGH INFO rows are excluded. Candidates are
ranked by canonical gold-predicate count, official evidence count, and page
count. The task exposes relevant text windows and complete relevant tables
without evidence labels; P_gold uses one official evidence set and its verdict.

Official source pages:

- HoVer: https://github.com/hover-nlp/hover
- FEVEROUS: https://fever.ai/dataset/feverous.html

```bash
# HoVer sentence indexing requires a local CoreNLP 3.9.2 server once:
# java -mx4g -cp '*' edu.stanford.nlp.pipeline.StanfordCoreNLPServer \
#   -port 9001 -timeout 15000 -quiet true
python scripts/build_hover_sentence_cache.py --candidate-limit 1000
python scripts/build_datasets.py --dataset hover_4hop_hard
python scripts/build_datasets.py --dataset feverous_hybrid_hard

python -m src.main --config configs/5.6luna.yaml --dataset hover_4hop_hard --limit 100 --experiment main --run-name hover_4hop_hard_100_5.6luna
python -m src.main --config configs/5.6luna.yaml --dataset feverous_hybrid_hard --limit 100 --experiment main --run-name feverous_hybrid_hard_100_5.6luna
```

# Code-Derived Predicates

A modular Python research prototype for generating reasoning explanations through code-derived predicates.

## Pipeline

```text
task T
  -> generate executable Python code C
  -> execute C and collect trace tau(C)
  -> extract AST predicates and execution predicates as P_raw
  -> distill essential predicates P_ess
  -> generate RA, RB, and RC
  -> plan evidence from P_ess + RA/RB/RC
  -> generate final explanation Rstar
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
python -m src.main --config configs/default.yaml --dataset entailmentbank --run-name <run> --stage rstar
python -m src.main --config configs/default.yaml --dataset entailmentbank --run-name <run> --stage judge_all
python -m src.main --config configs/default.yaml --dataset entailmentbank --run-name <run> --stage ablation
```

`--resume` skips ids already present in `results.jsonl`. LLM calls also use local cache from `llm.cache_dir`.

## Ablation

The ablation stage regenerates Rstar after removing input sources, then batch-judges all conditions:

```text
Rstar_complete
minus_P_ess
minus_R_A
minus_R_B
minus_R_C
P_ess_only
```

## Prompts

Edit `configs/prompts.yaml`. Active templates are:

```text
code_generation
R_A_direct_explanation
R_B_code_explanation
R_C_ast_backtranslation
predicate_distillation
R_star_evidence_plan
R_star_final
llm_judge
gold_predicate_normalization
predicate_match_sets_batch
```

## Datasets

Normalized JSONL files live under `data/raw/` and are configured in `configs/datasets.yaml`:

```text
entailmentbank.jsonl
proofwriter.jsonl
prontoqa.jsonl
```

For EntailmentBank, P_gold is derived from dataset `full_text_proof` during preprocessing.

## Tests

```bash
pytest
```

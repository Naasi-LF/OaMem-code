# OaMem Code

This repository contains the public experiment code and summary artifacts for OaMem, an operation-aware memory layer for long-term agent memory updates.

This is a clean code repository for citation in the manuscript. It intentionally excludes the paper source, local draft previews, raw benchmark data and API raw decision logs.

## What Is Included

- `experiments/`: retrieval, mechanism-check and API-decision experiment code.
- `results/final_hard_update/`: paper-facing summary results and metadata.
- `figures/build_figures.R`: R script for regenerating the paper-facing result plots from summary CSV files.
- `figures/generated/`: generated PDF figures.
- `figures/source_data/`: compact CSV source data for the generated figures.

## What Is Not Included

- Manuscript files, LaTeX sources or draft PDFs.
- Raw LongMemEval-S data files.
- API raw `jsonl` logs.
- Local preview images, Python caches or environment folders.

## Final OaMem Architecture

```text
OaMem = atomic memory
      + semantic retrieval backbone
      + update-key / slot reranking
      + fact-slot locked UPDATE routing
      + operation-aware candidate boundary
      + status lifecycle filtering
```

The public code follows this simplified paper-facing definition. The retrieval layer exposes same-slot active targets; fact-slot locked routing converts exposed UPDATE candidates into stable write targets; the ADD boundary and lifecycle filter prevent no-target and stale-target failures.

## Environment

The Python experiments use `uv` and Python 3.11+:

```bash
uv sync
```

The R figure script uses:

- `dplyr`
- `ggplot2`
- `ggrepel`
- `patchwork`
- `readr`
- `scales`
- `tidyr`
- `svglite`
- `ragg`

## Data

Download the LongMemEval-S cleaned split and place it at:

```text
data/raw/longmemeval_s_cleaned.json
```

The experiments were built from the LongMemEval-S cleaned split released as `LIXINYI33/longmemeval-s`.

## Reproducing The Main Runs

### Natural Hard-Update Retrieval

```bash
uv run python experiments/natural_update_suite.py \
  --data-path data/raw/longmemeval_s_cleaned.json \
  --output-dir results/final_hard_update/natural_update \
  --cases 500 \
  --raw-distractors 10000 \
  --atomic-distractors 10000 \
  --hard-negatives-per-case 2 \
  --seeds 11,23,41,61,67 \
  --query-variants exact_question,cue5,cue2,natural,answer_only \
  --methods "Raw RAG,Mem0,MemGPT,Zep,LangMem,OaMem" \
  --k-values 1,3,5,10 \
  --adaptive-budget 8
```

### Mechanism Checks

```bash
uv run python experiments/mechanisms_suite.py \
  --data-path data/raw/longmemeval_s_cleaned.json \
  --output-dir results/final_hard_update/mechanisms_natural \
  --cases 500 \
  --atomic-distractors 10000 \
  --query-variant natural \
  --k-values 1,3,5,10 \
  --adaptive-budget 8

uv run python experiments/mechanisms_suite.py \
  --data-path data/raw/longmemeval_s_cleaned.json \
  --output-dir results/final_hard_update/mechanisms_cue2 \
  --cases 500 \
  --atomic-distractors 10000 \
  --query-variant cue2 \
  --k-values 1,3,5,10 \
  --adaptive-budget 8
```

### API Decision Runs

```bash
export DEEPSEEK_API_KEY="..."

uv run python experiments/api_suite.py \
  --data-path data/raw/longmemeval_s_cleaned.json \
  --output-dir results/final_hard_update/api_natural \
  --model deepseek-v4-flash \
  --cases 200 \
  --distractors 1200 \
  --query-variant natural \
  --k 10 \
  --adaptive-budget 8 \
  --methods "Raw RAG,Mem0,MemGPT,Zep,LangMem,OaMem" \
  --oamem-slot-diagnostics

# For baseline replicated natural-query API rows, repeat the natural run with
# `--seed 11 --output-dir results/final_hard_update/api_natural_seed11` and
# `--seed 23 --output-dir results/final_hard_update/api_natural_seed23`.

# For the final OaMem row in the manuscript, run the same natural-query setting
# with fact-slot locked UPDATE routing:
uv run python experiments/api_suite.py \
  --data-path data/raw/longmemeval_s_cleaned.json \
  --output-dir results/final_hard_update/api_natural_deepseek_oamem_slot_lock_seed67 \
  --model deepseek-v4-flash \
  --cases 200 \
  --distractors 1200 \
  --query-variant natural \
  --k 10 \
  --adaptive-budget 8 \
  --methods "OaMem" \
  --decision-policy update-slot-lock \
  --oamem-slot-diagnostics

# Repeat the slot-lock run with `--seed 11` and `--seed 23`, writing to
# `api_natural_deepseek_oamem_slot_lock_seed11` and
# `api_natural_deepseek_oamem_slot_lock_seed23`.

uv run python experiments/api_suite.py \
  --data-path data/raw/longmemeval_s_cleaned.json \
  --output-dir results/final_hard_update/api_cue2 \
  --model deepseek-v4-flash \
  --cases 200 \
  --distractors 1200 \
  --query-variant cue2 \
  --k 10 \
  --adaptive-budget 8 \
  --methods "Raw RAG,Mem0,MemGPT,Zep,LangMem,OaMem" \
  --oamem-slot-diagnostics
```

## Regenerating Figures

```bash
Rscript figures/build_figures.R
```

The script reads `results/final_hard_update` and writes figures to `figures/generated/`.

## Results

The final paper-facing results are summarized in:

- `results/final_hard_update/README.md`
- `results/final_hard_update/API_SNAPSHOT.md`
- `results/final_hard_update/natural_update/SUMMARY.md`
- `results/final_hard_update/mechanisms_natural/SUMMARY.md`
- `results/final_hard_update/api_natural/SUMMARY.md`
- `results/final_hard_update/api_natural_seed11/SUMMARY.md`
- `results/final_hard_update/api_natural_seed23/SUMMARY.md`
- `results/final_hard_update/api_natural_deepseek_oamem_slot_lock_seed67/SUMMARY.md`
- `results/final_hard_update/api_natural_deepseek_oamem_slot_lock_seed11/SUMMARY.md`
- `results/final_hard_update/api_natural_deepseek_oamem_slot_lock_seed23/SUMMARY.md`

## License

No license has been specified yet.

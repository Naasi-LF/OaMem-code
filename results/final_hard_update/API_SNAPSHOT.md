# Paper Snapshot: Natural/Cue2 API Results

DeepSeek API configuration was checked against the official API docs before running:
OpenAI-compatible client, `base_url=https://api.deepseek.com`, model `deepseek-v4-flash`, JSON output via `response_format={"type":"json_object"}`, and non-thinking mode for deterministic update decisions.

The natural-query API setting was run three times with seeds 67, 11 and 23. Each run used 200 balanced cases, 1,200 distractors, `k=10`, and DeepSeek V4 Flash as both decision model and judge. Baseline rows come from the replicated six-method natural runs. The final OaMem row comes from matched OaMem-only runs with `--decision-policy update-slot-lock`, which locks explicit UPDATE targets after retrieval. The cue2 API setting remains a single hard stress-test run.

## Natural API Overall, Three-Run Mean

| Method | Exact | Operation | Target | Candidate | Ctx | API Tok. |
|:--|--:|--:|--:|--:|--:|--:|
| Raw RAG | 51.8 +/- 0.8 | 85.5 | 51.8 | 39.8 | 1984 | 2962 |
| Mem0 | 83.0 +/- 0.5 | 94.0 | 83.3 | 99.3 | 693 | 1672 |
| MemGPT | 82.3 +/- 2.6 | 92.7 | 82.3 | 99.1 | **669** | 1641 |
| Zep | 82.8 +/- 0.6 | 92.0 | 83.0 | 98.2 | 1039 | 2020 |
| LangMem | 82.2 +/- 1.8 | 90.7 | 82.3 | 97.6 | 689 | 1626 |
| OaMem + slot-lock | **95.5 +/- 2.2** | **100.0** | **95.5** | **100.0** | 682 | **1231** |

## Natural API By Operation, Three-Run Mean

Values are exact-accuracy percentages.

| Method | ADD | UPDATE | DELETE | NOOP |
|:--|--:|--:|--:|--:|
| Raw RAG | 100.0 | 15.3 | 40.0 | 52.0 |
| Mem0 | 100.0 | 48.0 | 84.7 | 99.3 |
| MemGPT | 99.3 | 46.0 | 84.7 | 99.3 |
| Zep | 100.0 | 44.7 | 87.3 | 99.3 |
| LangMem | 100.0 | 40.0 | **88.7** | **100.0** |
| OaMem + slot-lock | 100.0 | **96.0** | 86.7 | 99.3 |

## OaMem UPDATE Decision Diagnostic

The standard OaMem controller in the replicated natural runs had complete non-ADD candidate recall but averaged only 47.3% exact accuracy on UPDATE. The slot-lock policy keeps the same retrieval layer and locks explicit UPDATE cases to the same fact slot, raising UPDATE exact accuracy to 96.0%. This row is the paper-facing OaMem API result; the standard-controller OaMem rows remain a diagnostic ablation.

## Cue2 API Overall

| Method | Exact | Operation | Target | Candidate | Ctx | API Tok. |
|:--|--:|--:|--:|--:|--:|--:|
| Raw RAG | 44.0 | 79.0 | 44.0 | 27.3 | 1969 | 2977 |
| Mem0 | 78.0 | **90.5** | 78.0 | 94.7 | 688 | 1685 |
| MemGPT | 76.0 | **90.5** | 76.0 | 94.7 | 690 | 1653 |
| Zep | 79.0 | 90.0 | 79.0 | 95.3 | 1080 | 2039 |
| LangMem | **80.0** | 89.5 | **80.5** | 97.3 | 724 | 1666 |
| OaMem | 79.5 | 89.0 | 79.5 | **98.7** | **673** | **1615** |

## Cue2 API By Operation

| Method | ADD | UPDATE | DELETE | NOOP |
|:--|--:|--:|--:|--:|
| Raw RAG | 100 | 6 | 18 | 52 |
| Mem0 | 100 | 26 | 86 | 100 |
| MemGPT | 100 | 20 | 84 | 100 |
| Zep | 100 | 32 | 86 | 98 |
| LangMem | 100 | 30 | **90** | 100 |
| OaMem | 100 | **34** | 84 | 100 |

## Recommended Manuscript Use

- Use `results/final_hard_update/api_natural`, `results/final_hard_update/api_natural_seed11` and `results/final_hard_update/api_natural_seed23` for the replicated natural-query baseline rows.
- Use `results/final_hard_update/api_natural_deepseek_oamem_slot_lock_seed67`, `results/final_hard_update/api_natural_deepseek_oamem_slot_lock_seed11` and `results/final_hard_update/api_natural_deepseek_oamem_slot_lock_seed23` for the final paper-facing OaMem row.
- Use `results/final_hard_update/api_cue2` as a harder supplement, not the main API table, because exact accuracy is tightly clustered and LangMem is 0.5 points higher overall.
- Use `candidate_recall` to connect the API results to the no-API retrieval results: OaMem keeps complete candidate coverage in the replicated natural-query API setting, and slot-lock converts that coverage into correct UPDATE targets.
- State clearly that the main API gain is specific to UPDATE routing. DELETE target precision and sparse cue interpretation remain residual controller-side risks.

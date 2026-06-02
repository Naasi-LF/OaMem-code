# Final Hard-Update Result Package

This directory freezes the paper-facing hard-update results. The manuscript tables and R figure pipeline should read from this package, not from temporary run directories.

## Included Runs

| Folder | Role | Generator |
|:--|:--|:--|
| `natural_update` | Main no-API retrieval result | `experiments/natural_update_suite.py` |
| `mechanisms_natural` | Main mechanism checks | `experiments/mechanisms_suite.py --query-variant natural` |
| `mechanisms_cue2` | Hard mechanism supplement | `experiments/mechanisms_suite.py --query-variant cue2` |
| `api_natural` | Main API result, seed 67 | `experiments/api_suite.py --query-variant natural` |
| `api_natural_seed11` | Replicated natural API result, seed 11 | `experiments/api_suite.py --query-variant natural --seed 11` |
| `api_natural_seed23` | Replicated natural API result, seed 23 | `experiments/api_suite.py --query-variant natural --seed 23` |
| `api_natural_deepseek_oamem_slot_lock_seed67` | Final OaMem API result, seed 67 | `experiments/api_suite.py --query-variant natural --methods OaMem --decision-policy update-slot-lock` |
| `api_natural_deepseek_oamem_slot_lock_seed11` | Final OaMem API result, seed 11 | `experiments/api_suite.py --query-variant natural --methods OaMem --decision-policy update-slot-lock --seed 11` |
| `api_natural_deepseek_oamem_slot_lock_seed23` | Final OaMem API result, seed 23 | `experiments/api_suite.py --query-variant natural --methods OaMem --decision-policy update-slot-lock --seed 23` |
| `api_cue2` | Hard API supplement | `experiments/api_suite.py --query-variant cue2` |
| `API_SNAPSHOT.md` | Compact API numbers for manuscript tables | derived from the replicated natural API runs, OaMem slot-lock runs and `api_cue2` |

## Main Numbers

### API, Natural Query Variant

Values are three-run means over seeds 67, 11 and 23. Exact reports mean +/- standard deviation. Baseline rows use the replicated six-method natural runs. The final OaMem row uses matched OaMem-only runs with fact-slot locked UPDATE routing.

| Method | Exact | Candidate | API Tok. |
|:--|--:|--:|--:|
| Raw RAG | 51.8 +/- 0.8 | 39.8 | 2962 |
| Mem0 | 83.0 +/- 0.5 | 99.3 | 1672 |
| MemGPT | 82.3 +/- 2.6 | 99.1 | 1641 |
| Zep | 82.8 +/- 0.6 | 98.2 | 2020 |
| LangMem | 82.2 +/- 1.8 | 97.6 | 1626 |
| OaMem + slot-lock | **95.5 +/- 2.2** | **100.0** | **1231** |

### API UPDATE Decision Diagnostic

| OaMem policy | UPDATE exact |
|:--|--:|
| Standard controller | 47.3 |
| Fact-slot locked routing | **96.0** |

### No-API Retrieval, k=3

| Method | Cue2 R@3 | Natural R@3 |
|:--|--:|--:|
| Raw RAG | 5.5 +/- 0.9 | 9.6 +/- 2.1 |
| Mem0 | 73.0 +/- 2.5 | 88.1 +/- 1.4 |
| MemGPT | 73.2 +/- 2.1 | 88.8 +/- 1.3 |
| Zep | 78.4 +/- 2.5 | 89.8 +/- 2.0 |
| LangMem | 77.7 +/- 2.1 | 81.8 +/- 1.7 |
| OaMem | **87.9 +/- 1.5** | **95.9 +/- 0.9** |

### UPDATE Slice, k=3

| Method | Cue2 UPDATE R@3 | Natural UPDATE R@3 |
|:--|--:|--:|
| Raw RAG | 0.5 +/- 0.4 | 3.7 +/- 1.5 |
| Mem0 | 40.2 +/- 5.4 | 70.6 +/- 4.1 |
| MemGPT | 40.2 +/- 4.5 | 72.8 +/- 2.9 |
| Zep | 55.0 +/- 5.3 | 80.2 +/- 4.2 |
| LangMem | 58.2 +/- 4.9 | 68.3 +/- 3.0 |
| OaMem | **80.2 +/- 3.1** | **96.2 +/- 1.5** |

## Manuscript Policy

- Use `api_natural`, `api_natural_seed11` and `api_natural_seed23` for the replicated natural-query baseline rows and the standard-controller OaMem diagnostic.
- Use `api_natural_deepseek_oamem_slot_lock_seed67`, `api_natural_deepseek_oamem_slot_lock_seed11` and `api_natural_deepseek_oamem_slot_lock_seed23` for the final OaMem API row.
- Use `natural_update` for the main no-API retrieval table, especially the `natural` and `cue2` variants.
- Use `mechanisms_natural` for the main mechanism checks.
- Use `api_cue2` and `mechanisms_cue2` only as hard cue-only supplements.

# Final Hard-Update Result Package

This directory freezes the paper-facing hard-update results. The manuscript tables and R figure pipeline should read from this package, not from temporary run directories.

## Included Runs

| Folder | Role | Generator |
|:--|:--|:--|
| `natural_update` | Main no-API retrieval result | `experiments/natural_update_suite.py` |
| `mechanisms_natural` | Main mechanism checks | `experiments/mechanisms_suite.py --query-variant natural` |
| `mechanisms_cue2` | Hard mechanism supplement | `experiments/mechanisms_suite.py --query-variant cue2` |
| `api_natural` | Main API result | `experiments/api_suite.py --query-variant natural` |
| `api_cue2` | Hard API supplement | `experiments/api_suite.py --query-variant cue2` |
| `API_SNAPSHOT.md` | Compact API numbers for manuscript tables | derived from `api_natural` and `api_cue2` |

## Main Numbers

### API, Natural Query Variant

| Method | Exact | Candidate | API Tok. |
|:--|--:|--:|--:|
| Raw RAG | 52.0 | 38.7 | 3009 |
| Mem0 | 83.5 | 98.7 | 1678 |
| MemGPT | 83.0 | 98.7 | 1651 |
| Zep | 83.5 | 96.7 | 2028 |
| LangMem | 80.5 | 98.0 | 1643 |
| OaMem | **85.0** | **100.0** | **1623** |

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

- Use `api_natural` for the main API table.
- Use `natural_update` for the main no-API retrieval table, especially the `natural` and `cue2` variants.
- Use `mechanisms_natural` for the main mechanism checks.
- Use `api_cue2` and `mechanisms_cue2` only as hard cue-only supplements.

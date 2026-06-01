# Paper Snapshot: Natural/Cue2 API Results

DeepSeek API configuration was checked against the official API docs before running:
OpenAI-compatible client, `base_url=https://api.deepseek.com`, model `deepseek-v4-flash`, JSON output via `response_format={"type":"json_object"}`, and non-thinking mode for deterministic update decisions.

Both runs used 200 balanced cases, 1,200 distractors, `k=10`, six methods, and DeepSeek V4 Flash as both decision model and judge.

## Natural API Overall

| Method | Exact | Operation | Target | Candidate | Ctx | API Tok. |
|:--|--:|--:|--:|--:|--:|--:|
| Raw RAG | 52.0 | 85.0 | 52.0 | 38.7 | 1963 | 3009 |
| Mem0 | 83.5 | **94.5** | 83.5 | 98.7 | 697 | 1678 |
| MemGPT | 83.0 | 94.0 | 83.0 | 98.7 | 681 | 1651 |
| Zep | 83.5 | 94.0 | 84.0 | 96.7 | 1047 | 2028 |
| LangMem | 80.5 | 90.5 | 81.0 | 98.0 | 702 | 1643 |
| OaMem | **85.0** | 93.5 | **85.0** | **100.0** | **680** | **1623** |

## Natural API By Operation

| Method | ADD | UPDATE | DELETE | NOOP |
|:--|--:|--:|--:|--:|
| Raw RAG | 100 | 18 | 38 | 52 |
| Mem0 | 100 | 44 | 90 | 100 |
| MemGPT | 100 | 44 | 88 | 100 |
| Zep | 100 | 46 | 90 | 98 |
| LangMem | 100 | 34 | 88 | 100 |
| OaMem | 100 | **50** | 90 | 100 |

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

- Use `results/final_hard_update/api_natural` for the main API table.
- Use `results/final_hard_update/api_cue2` as a harder supplement, not the main API table, because exact accuracy is tightly clustered and LangMem is 0.5 points higher overall.
- Use `candidate_recall` to connect the API results to the no-API retrieval results: OaMem keeps the best candidate coverage in both natural and cue2.
- State clearly that hard-query API evaluation exposes a second bottleneck: even when the correct target is retrieved, the LLM controller can still confuse UPDATE with ADD/NOOP under sparse update cues.

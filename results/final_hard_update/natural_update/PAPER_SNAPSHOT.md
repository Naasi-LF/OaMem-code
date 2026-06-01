# Paper Snapshot: Natural Hard-Update Results

Use this file as the staging note before rewriting the manuscript tables.

## Main Retrieval Table, k=3

| Method | Cue2 R@3 | Cue2 Ctx | Natural R@3 | Natural Ctx |
|:--|--:|--:|--:|--:|
| Raw RAG | 5.5 +/- 0.9 | 1901 | 9.6 +/- 2.1 | 2087 |
| Mem0 | 73.0 +/- 2.5 | 157 | 88.1 +/- 1.4 | 160 |
| MemGPT | 73.2 +/- 2.1 | 146 | 88.8 +/- 1.3 | 148 |
| Zep | 78.4 +/- 2.5 | 251 | 89.8 +/- 2.0 | 245 |
| LangMem | 77.7 +/- 2.1 | 169 | 81.8 +/- 1.7 | 166 |
| OaMem | **87.9 +/- 1.5** | 157 | **95.9 +/- 0.9** | 160 |

## UPDATE Slice, k=3

| Method | Cue2 UPDATE R@3 | Cue2 Rank | Natural UPDATE R@3 | Natural Rank |
|:--|--:|--:|--:|--:|
| Raw RAG | 0.5 +/- 0.4 | 2.33 | 3.7 +/- 1.5 | 1.96 |
| Mem0 | 40.2 +/- 5.4 | 1.72 | 70.6 +/- 4.1 | 1.47 |
| MemGPT | 40.2 +/- 4.5 | 1.66 | 72.8 +/- 2.9 | 1.48 |
| Zep | 55.0 +/- 5.3 | 1.75 | 80.2 +/- 4.2 | 1.36 |
| LangMem | 58.2 +/- 4.9 | 1.57 | 68.3 +/- 3.0 | 1.55 |
| OaMem | **80.2 +/- 3.1** | 1.39 | **96.2 +/- 1.5** | 1.22 |

## Difficulty Gradient, Overall k=3

| Method | Answer-only | Cue2 | Cue5 | Exact question | Natural |
|:--|--:|--:|--:|--:|--:|
| Raw RAG | 4.1 | 5.5 | 18.7 | 26.8 | 9.6 |
| Mem0 | 25.2 | 73.0 | 96.0 | 99.6 | 88.1 |
| MemGPT | 25.5 | 73.2 | 96.5 | 99.6 | 88.8 |
| Zep | 18.0 | 78.4 | 97.8 | 95.5 | 89.8 |
| LangMem | 22.5 | 77.7 | 88.9 | 86.7 | 81.8 |
| OaMem | 24.4 | **87.9** | **99.7** | **100.0** | **95.9** |

## Mechanism Checks, Overall k=3

| Variant | OaMem-full | No-slot-rerank | Slot-only | Semantic-only |
|:--|--:|--:|--:|--:|
| Natural | **97.3** | 89.6 | 96.5 | 89.6 |
| Cue2 | **89.3** | 75.5 | 84.8 | 75.5 |

## Recommended Manuscript Use

- Make the natural hard-update table the candidate main no-API result.
- Use exact-question results as a controlled/oracle-slot mechanism check, not as the main evidence.
- Keep ADD leakage and lifecycle tables because those remain clean and central to the method.
- Rerun the API suite with `--query-variant natural` and `--query-variant cue2` before replacing the API table.

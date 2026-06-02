# Final API Results

This is the formal LLM-as-Judge update-decision experiment.

## Setup

- Cases per method: 200
- Methods: Raw RAG, Mem0, MemGPT, Zep, LangMem, OaMem
- Query variant: natural
- Distractors: 1200
- k: 10
- OaMem architecture: semantic backbone + update-key slot reranking + ADD suppression + status filtering
- OaMem final budget: 8
- Model: deepseek-v4-flash
- Judge model: deepseek-v4-flash
- Decision retries: 1
- ADD boundary guidance: True

## Overall

| method   |   cases |   judge_accuracy |   exact_accuracy |   operation_accuracy |   target_accuracy |   candidate_recall |   avg_context_tokens |   avg_api_tokens |   avg_latency_s |
|:---------|--------:|-----------------:|-----------------:|---------------------:|------------------:|-------------------:|---------------------:|-----------------:|----------------:|
| LangMem  |     200 |            0.84  |            0.84  |                0.92  |             0.84  |              0.967 |              670.49  |          1605.12 |           1.804 |
| Mem0     |     200 |            0.825 |            0.825 |                0.94  |             0.825 |              0.993 |              677.895 |          1664.2  |           1.834 |
| Zep      |     200 |            0.825 |            0.825 |                0.915 |             0.825 |              0.993 |             1024.96  |          2008.95 |           1.708 |
| OaMem    |     200 |            0.82  |            0.82  |                0.93  |             0.82  |              1     |              675.785 |          1621.12 |           1.815 |
| MemGPT   |     200 |            0.795 |            0.795 |                0.9   |             0.795 |              0.987 |              643.39  |          1621.48 |           1.753 |
| Raw RAG  |     200 |            0.525 |            0.525 |                0.85  |             0.525 |              0.42  |             2006.7   |          2948.64 |           1.753 |

## By Operation

| gold_operation   | method   |   cases |   judge_accuracy |   exact_accuracy |   operation_accuracy |   target_accuracy |   candidate_recall |   avg_context_tokens |   avg_api_tokens |
|:-----------------|:---------|--------:|-----------------:|-----------------:|---------------------:|------------------:|-------------------:|---------------------:|-----------------:|
| ADD              | LangMem  |      50 |             1    |             1    |                 1    |              1    |                    |               567.46 |          1494.5  |
| ADD              | Mem0     |      50 |             1    |             1    |                 1    |              1    |                    |               641.76 |          1619.22 |
| ADD              | OaMem    |      50 |             1    |             1    |                 1    |              1    |                    |                 0    |           641.34 |
| ADD              | Raw RAG  |      50 |             1    |             1    |                 1    |              1    |                    |              2026.18 |          2848.94 |
| ADD              | Zep      |      50 |             1    |             1    |                 1    |              1    |                    |              1039.64 |          2001.38 |
| ADD              | MemGPT   |      50 |             0.98 |             0.98 |                 0.98 |              0.98 |                    |               626.42 |          1593.1  |
| DELETE           | LangMem  |      50 |             0.88 |             0.88 |                 1    |              0.88 |               1    |               683.48 |          1612.54 |
| DELETE           | Zep      |      50 |             0.84 |             0.84 |                 0.98 |              0.84 |               0.98 |              1084.98 |          2077.86 |
| DELETE           | Mem0     |      50 |             0.82 |             0.82 |                 1    |              0.82 |               1    |               623.88 |          1631.88 |
| DELETE           | MemGPT   |      50 |             0.82 |             0.82 |                 1    |              0.82 |               1    |               598.42 |          1599.2  |
| DELETE           | OaMem    |      50 |             0.82 |             0.82 |                 1    |              0.82 |               1    |               855.9  |          1913.6  |
| DELETE           | Raw RAG  |      50 |             0.44 |             0.44 |                 0.96 |              0.44 |               0.48 |              2031.24 |          2944.72 |
| NOOP             | LangMem  |      50 |             1    |             1    |                 1    |              1    |               1    |               747.34 |          1700.54 |
| NOOP             | Zep      |      50 |             1    |             1    |                 1    |              1    |               1    |              1031.52 |          2037.32 |
| NOOP             | Mem0     |      50 |             0.98 |             0.98 |                 1    |              0.98 |               1    |               757.9  |          1744.38 |
| NOOP             | MemGPT   |      50 |             0.98 |             0.98 |                 1    |              0.98 |               1    |               712.42 |          1691.7  |
| NOOP             | OaMem    |      50 |             0.98 |             0.98 |                 1    |              0.98 |               1    |               941.52 |          1992.34 |
| NOOP             | Raw RAG  |      50 |             0.54 |             0.54 |                 1    |              0.54 |               0.6  |              1998.12 |          3078    |
| UPDATE           | Mem0     |      50 |             0.5  |             0.5  |                 0.76 |              0.5  |               0.98 |               688.04 |          1661.34 |
| UPDATE           | LangMem  |      50 |             0.48 |             0.48 |                 0.68 |              0.48 |               0.9  |               683.68 |          1612.92 |
| UPDATE           | OaMem    |      50 |             0.48 |             0.48 |                 0.72 |              0.48 |               1    |               905.72 |          1937.18 |
| UPDATE           | Zep      |      50 |             0.46 |             0.46 |                 0.68 |              0.46 |               1    |               943.72 |          1919.26 |
| UPDATE           | MemGPT   |      50 |             0.4  |             0.4  |                 0.62 |              0.4  |               0.96 |               636.3  |          1601.92 |
| UPDATE           | Raw RAG  |      50 |             0.12 |             0.12 |                 0.44 |              0.12 |               0.18 |              1971.28 |          2922.92 |

## Notes

- `exact_accuracy` requires both operation and target memory id to match.
- `candidate_recall` is measured only for UPDATE / DELETE / NOOP.
- ADD cases have no target memory; for OaMem they usually carry an empty candidate set by design.

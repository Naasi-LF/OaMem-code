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
| MemGPT   |     200 |            0.845 |            0.845 |                0.94  |             0.845 |              1     |              683.925 |          1650.73 |           1.841 |
| OaMem    |     200 |            0.83  |            0.83  |                0.91  |             0.83  |              1     |              690.23  |          1623.14 |           1.754 |
| Mem0     |     200 |            0.83  |            0.83  |                0.935 |             0.84  |              1     |              703.86  |          1673.62 |           1.814 |
| Zep      |     200 |            0.825 |            0.825 |                0.905 |             0.825 |              0.987 |             1045.62  |          2024.16 |           1.901 |
| LangMem  |     200 |            0.82  |            0.82  |                0.895 |             0.82  |              0.98  |              694.21  |          1630.19 |           1.82  |
| Raw RAG  |     200 |            0.51  |            0.51  |                0.865 |             0.51  |              0.387 |             1981.42  |          2927.27 |           1.738 |

## By Operation

| gold_operation   | method   |   cases |   judge_accuracy |   exact_accuracy |   operation_accuracy |   target_accuracy |   candidate_recall |   avg_context_tokens |   avg_api_tokens |
|:-----------------|:---------|--------:|-----------------:|-----------------:|---------------------:|------------------:|-------------------:|---------------------:|-----------------:|
| ADD              | LangMem  |      50 |             1    |             1    |                 1    |              1    |                    |               621.02 |          1529.68 |
| ADD              | Mem0     |      50 |             1    |             1    |                 1    |              1    |                    |               658.42 |          1600.94 |
| ADD              | MemGPT   |      50 |             1    |             1    |                 1    |              1    |                    |               663.08 |          1596.74 |
| ADD              | OaMem    |      50 |             1    |             1    |                 1    |              1    |                    |                 0    |           644.16 |
| ADD              | Raw RAG  |      50 |             1    |             1    |                 1    |              1    |                    |              1978.9  |          2864.54 |
| ADD              | Zep      |      50 |             1    |             1    |                 1    |              1    |                    |              1085.5  |          2023.04 |
| DELETE           | LangMem  |      50 |             0.9  |             0.9  |                 1    |              0.9  |               1    |               712.74 |          1635.7  |
| DELETE           | OaMem    |      50 |             0.88 |             0.88 |                 1    |              0.88 |               1    |               895.94 |          1933.3  |
| DELETE           | Zep      |      50 |             0.88 |             0.88 |                 0.98 |              0.88 |               0.96 |              1127.36 |          2098.32 |
| DELETE           | MemGPT   |      50 |             0.84 |             0.84 |                 1    |              0.84 |               1    |               680.9  |          1662.56 |
| DELETE           | Mem0     |      50 |             0.82 |             0.82 |                 1    |              0.82 |               1    |               682.82 |          1680.62 |
| DELETE           | Raw RAG  |      50 |             0.38 |             0.38 |                 0.98 |              0.38 |               0.44 |              1994.62 |          2917.38 |
| NOOP             | LangMem  |      50 |             1    |             1    |                 1    |              1    |               1    |               760.3  |          1694.06 |
| NOOP             | Mem0     |      50 |             1    |             1    |                 1    |              1    |               1    |               763.5  |          1735.24 |
| NOOP             | MemGPT   |      50 |             1    |             1    |                 1    |              1    |               1    |               721.8  |          1689.24 |
| NOOP             | OaMem    |      50 |             1    |             1    |                 1    |              1    |               1    |               943.06 |          1978.38 |
| NOOP             | Zep      |      50 |             1    |             1    |                 1    |              1    |               1    |              1032.94 |          2040.84 |
| NOOP             | Raw RAG  |      50 |             0.5  |             0.5  |                 1    |              0.5  |               0.54 |              1978.7  |          3017.92 |
| UPDATE           | MemGPT   |      50 |             0.54 |             0.54 |                 0.76 |              0.54 |               1    |               669.92 |          1654.38 |
| UPDATE           | Mem0     |      50 |             0.5  |             0.5  |                 0.74 |              0.54 |               1    |               710.7  |          1677.68 |
| UPDATE           | OaMem    |      50 |             0.44 |             0.44 |                 0.64 |              0.44 |               1    |               921.92 |          1936.72 |
| UPDATE           | Zep      |      50 |             0.42 |             0.42 |                 0.64 |              0.42 |               1    |               936.68 |          1934.46 |
| UPDATE           | LangMem  |      50 |             0.38 |             0.38 |                 0.58 |              0.38 |               0.94 |               682.78 |          1661.34 |
| UPDATE           | Raw RAG  |      50 |             0.16 |             0.16 |                 0.48 |              0.16 |               0.18 |              1973.48 |          2909.24 |

## Notes

- `exact_accuracy` requires both operation and target memory id to match.
- `candidate_recall` is measured only for UPDATE / DELETE / NOOP.
- ADD cases have no target memory; for OaMem they usually carry an empty candidate set by design.

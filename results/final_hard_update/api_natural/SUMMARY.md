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
| OaMem    |     200 |            0.85  |            0.85  |                0.935 |             0.85  |              1     |              679.7   |          1623.07 |           1.883 |
| Mem0     |     200 |            0.835 |            0.835 |                0.945 |             0.835 |              0.987 |              697.08  |          1678.22 |           1.91  |
| Zep      |     200 |            0.835 |            0.835 |                0.94  |             0.84  |              0.967 |             1047.23  |          2027.61 |           1.881 |
| MemGPT   |     200 |            0.83  |            0.83  |                0.94  |             0.83  |              0.987 |              680.97  |          1650.64 |           1.937 |
| LangMem  |     200 |            0.805 |            0.805 |                0.905 |             0.81  |              0.98  |              702.235 |          1643.14 |           1.862 |
| Raw RAG  |     200 |            0.52  |            0.52  |                0.85  |             0.52  |              0.387 |             1962.96  |          3009.26 |           1.932 |

## By Operation

| gold_operation   | method   |   cases |   judge_accuracy |   exact_accuracy |   operation_accuracy |   target_accuracy |   candidate_recall |   avg_context_tokens |   avg_api_tokens |
|:-----------------|:---------|--------:|-----------------:|-----------------:|---------------------:|------------------:|-------------------:|---------------------:|-----------------:|
| ADD              | LangMem  |      50 |             1    |             1    |                 1    |              1    |                    |               651.02 |          1546.8  |
| ADD              | Mem0     |      50 |             1    |             1    |                 1    |              1    |                    |               683.36 |          1632.48 |
| ADD              | MemGPT   |      50 |             1    |             1    |                 1    |              1    |                    |               733.48 |          1658.1  |
| ADD              | OaMem    |      50 |             1    |             1    |                 1    |              1    |                    |                 0    |           641.74 |
| ADD              | Raw RAG  |      50 |             1    |             1    |                 1    |              1    |                    |              1976.98 |          2878.98 |
| ADD              | Zep      |      50 |             1    |             1    |                 1    |              1    |                    |              1124.68 |          2062.12 |
| DELETE           | Mem0     |      50 |             0.9  |             0.9  |                 1    |              0.9  |               1    |               643.56 |          1652.16 |
| DELETE           | OaMem    |      50 |             0.9  |             0.9  |                 1    |              0.9  |               1    |               882.56 |          1947.2  |
| DELETE           | Zep      |      50 |             0.9  |             0.9  |                 1    |              0.9  |               1    |              1087.76 |          2060.02 |
| DELETE           | LangMem  |      50 |             0.88 |             0.88 |                 0.98 |              0.9  |               1    |               701.16 |          1663.36 |
| DELETE           | MemGPT   |      50 |             0.88 |             0.88 |                 1    |              0.88 |               1    |               615.62 |          1620.04 |
| DELETE           | Raw RAG  |      50 |             0.38 |             0.38 |                 0.86 |              0.38 |               0.38 |              1910.56 |          3079.06 |
| NOOP             | LangMem  |      50 |             1    |             1    |                 1    |              1    |               1    |               750.5  |          1688.38 |
| NOOP             | Mem0     |      50 |             1    |             1    |                 1    |              1    |               1    |               750.26 |          1724.04 |
| NOOP             | MemGPT   |      50 |             1    |             1    |                 1    |              1    |               1    |               704.3  |          1668.74 |
| NOOP             | OaMem    |      50 |             1    |             1    |                 1    |              1    |               1    |               933.7  |          1973.26 |
| NOOP             | Zep      |      50 |             0.98 |             0.98 |                 1    |              0.98 |               0.98 |              1014.32 |          2014.94 |
| NOOP             | Raw RAG  |      50 |             0.52 |             0.52 |                 1    |              0.52 |               0.56 |              1988.26 |          3082.48 |
| UPDATE           | OaMem    |      50 |             0.5  |             0.5  |                 0.74 |              0.5  |               1    |               902.54 |          1930.08 |
| UPDATE           | Zep      |      50 |             0.46 |             0.46 |                 0.76 |              0.48 |               0.92 |               962.18 |          1973.34 |
| UPDATE           | Mem0     |      50 |             0.44 |             0.44 |                 0.78 |              0.44 |               0.96 |               711.14 |          1704.22 |
| UPDATE           | MemGPT   |      50 |             0.44 |             0.44 |                 0.76 |              0.44 |               0.96 |               670.48 |          1655.68 |
| UPDATE           | LangMem  |      50 |             0.34 |             0.34 |                 0.64 |              0.34 |               0.94 |               706.26 |          1674.04 |
| UPDATE           | Raw RAG  |      50 |             0.18 |             0.18 |                 0.54 |              0.18 |               0.22 |              1976.06 |          2996.5  |

## Notes

- `exact_accuracy` requires both operation and target memory id to match.
- `candidate_recall` is measured only for UPDATE / DELETE / NOOP.
- ADD cases have no target memory; for OaMem they usually carry an empty candidate set by design.

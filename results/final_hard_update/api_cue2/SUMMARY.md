# Final API Results

This is the formal LLM-as-Judge update-decision experiment.

## Setup

- Cases per method: 200
- Methods: Raw RAG, Mem0, MemGPT, Zep, LangMem, OaMem
- Query variant: cue2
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
| LangMem  |     200 |            0.8   |            0.8   |                0.895 |             0.805 |              0.973 |              723.68  |          1665.57 |           2.172 |
| OaMem    |     200 |            0.795 |            0.795 |                0.89  |             0.795 |              0.987 |              672.71  |          1615.41 |           2.309 |
| Zep      |     200 |            0.79  |            0.79  |                0.9   |             0.79  |              0.953 |             1079.81  |          2039.3  |           2.146 |
| Mem0     |     200 |            0.78  |            0.78  |                0.905 |             0.78  |              0.947 |              688.31  |          1684.95 |           2.126 |
| MemGPT   |     200 |            0.76  |            0.76  |                0.905 |             0.76  |              0.947 |              690.005 |          1653.28 |           2.087 |
| Raw RAG  |     200 |            0.44  |            0.44  |                0.79  |             0.44  |              0.273 |             1969.01  |          2977.04 |           2.2   |

## By Operation

| gold_operation   | method   |   cases |   judge_accuracy |   exact_accuracy |   operation_accuracy |   target_accuracy |   candidate_recall |   avg_context_tokens |   avg_api_tokens |
|:-----------------|:---------|--------:|-----------------:|-----------------:|---------------------:|------------------:|-------------------:|---------------------:|-----------------:|
| ADD              | LangMem  |      50 |             1    |             1    |                 1    |              1    |                    |               655.94 |          1556.44 |
| ADD              | Mem0     |      50 |             1    |             1    |                 1    |              1    |                    |               664.48 |          1616.56 |
| ADD              | MemGPT   |      50 |             1    |             1    |                 1    |              1    |                    |               764.18 |          1681.84 |
| ADD              | OaMem    |      50 |             1    |             1    |                 1    |              1    |                    |                 0    |           637.82 |
| ADD              | Raw RAG  |      50 |             1    |             1    |                 1    |              1    |                    |              1986.84 |          2888.68 |
| ADD              | Zep      |      50 |             1    |             1    |                 1    |              1    |                    |              1192.1  |          2111.58 |
| DELETE           | LangMem  |      50 |             0.9  |             0.9  |                 0.98 |              0.92 |               1    |               749.56 |          1725.06 |
| DELETE           | Mem0     |      50 |             0.86 |             0.86 |                 1    |              0.86 |               0.98 |               641.92 |          1667.62 |
| DELETE           | Zep      |      50 |             0.86 |             0.86 |                 1    |              0.86 |               0.98 |              1163.14 |          2120.36 |
| DELETE           | MemGPT   |      50 |             0.84 |             0.84 |                 1    |              0.84 |               0.98 |               630.52 |          1643.64 |
| DELETE           | OaMem    |      50 |             0.84 |             0.84 |                 1    |              0.84 |               0.98 |               870.48 |          1941.78 |
| DELETE           | Raw RAG  |      50 |             0.18 |             0.18 |                 0.92 |              0.18 |               0.18 |              1916.46 |          2931.2  |
| NOOP             | LangMem  |      50 |             1    |             1    |                 1    |              1    |               1    |               768.46 |          1709.1  |
| NOOP             | Mem0     |      50 |             1    |             1    |                 1    |              1    |               1    |               754.14 |          1722    |
| NOOP             | MemGPT   |      50 |             1    |             1    |                 1    |              1    |               1    |               709.42 |          1670.96 |
| NOOP             | OaMem    |      50 |             1    |             1    |                 1    |              1    |               1    |               927.86 |          1964.94 |
| NOOP             | Zep      |      50 |             0.98 |             0.98 |                 1    |              0.98 |               0.98 |              1009.86 |          2003.04 |
| NOOP             | Raw RAG  |      50 |             0.52 |             0.52 |                 0.98 |              0.52 |               0.56 |              1994.44 |          3192.84 |
| UPDATE           | OaMem    |      50 |             0.34 |             0.34 |                 0.56 |              0.34 |               0.98 |               892.5  |          1917.12 |
| UPDATE           | Zep      |      50 |             0.32 |             0.32 |                 0.6  |              0.32 |               0.9  |               954.14 |          1922.2  |
| UPDATE           | LangMem  |      50 |             0.3  |             0.3  |                 0.6  |              0.3  |               0.92 |               720.76 |          1671.68 |
| UPDATE           | Mem0     |      50 |             0.26 |             0.26 |                 0.62 |              0.26 |               0.86 |               692.7  |          1733.62 |
| UPDATE           | MemGPT   |      50 |             0.2  |             0.2  |                 0.62 |              0.2  |               0.86 |               655.9  |          1616.68 |
| UPDATE           | Raw RAG  |      50 |             0.06 |             0.06 |                 0.26 |              0.06 |               0.08 |              1978.3  |          2895.44 |

## Notes

- `exact_accuracy` requires both operation and target memory id to match.
- `candidate_recall` is measured only for UPDATE / DELETE / NOOP.
- ADD cases have no target memory; for OaMem they usually carry an empty candidate set by design.

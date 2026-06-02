# Final API Results

This is the formal LLM-as-Judge update-decision experiment.

## Setup

- Cases per method: 200
- Methods: OaMem
- Query variant: natural
- Operation filter: none
- Distractors: 1200
- k: 10
- OaMem retrieval architecture: semantic backbone + update-key slot reranking + ADD suppression + status filtering
- OaMem final budget: 8
- Model: deepseek-v4-flash
- Judge model: deepseek-v4-flash
- Decision retries: 1
- Decision policy: update-slot-lock
- UPDATE verifier top-n: 3
- UPDATE lock top-n: 3
- ADD boundary guidance: True

## Overall

| method   |   cases |   judge_accuracy |   exact_accuracy |   operation_accuracy |   target_accuracy |   candidate_recall |   avg_context_tokens |   avg_api_tokens |   avg_latency_s |
|:---------|--------:|-----------------:|-----------------:|---------------------:|------------------:|-------------------:|---------------------:|-----------------:|----------------:|
| OaMem    |     200 |            0.965 |            0.965 |                    1 |             0.965 |                  1 |               690.23 |          1230.51 |           1.874 |

## By Operation

| gold_operation   | method   |   cases |   judge_accuracy |   exact_accuracy |   operation_accuracy |   target_accuracy |   candidate_recall |   avg_context_tokens |   avg_api_tokens |
|:-----------------|:---------|--------:|-----------------:|-----------------:|---------------------:|------------------:|-------------------:|---------------------:|-----------------:|
| ADD              | OaMem    |      50 |             1    |             1    |                    1 |              1    |                    |                 0    |           644.4  |
| DELETE           | OaMem    |      50 |             0.88 |             0.88 |                    1 |              0.88 |                  1 |               895.94 |          1933.6  |
| NOOP             | OaMem    |      50 |             1    |             1    |                    1 |              1    |                  1 |               943.06 |          1978.66 |
| UPDATE           | OaMem    |      50 |             0.98 |             0.98 |                    1 |              0.98 |                  1 |               921.92 |           365.38 |

## Decision Policy

| method   | decision_policy   |   cases |   policy_applied |
|:---------|:------------------|--------:|-----------------:|
| OaMem    | update-slot-lock  |     200 |             0.25 |

## Notes

- `exact_accuracy` requires both operation and target memory id to match.
- `candidate_recall` is measured only for UPDATE / DELETE / NOOP.
- ADD cases have no target memory; for OaMem they usually carry an empty candidate set by design.

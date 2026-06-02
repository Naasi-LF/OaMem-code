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
| OaMem    |     200 |             0.97 |             0.97 |                    1 |              0.97 |                  1 |                679.7 |          1231.81 |           1.901 |

## By Operation

| gold_operation   | method   |   cases |   judge_accuracy |   exact_accuracy |   operation_accuracy |   target_accuracy |   candidate_recall |   avg_context_tokens |   avg_api_tokens |
|:-----------------|:---------|--------:|-----------------:|-----------------:|---------------------:|------------------:|-------------------:|---------------------:|-----------------:|
| ADD              | OaMem    |      50 |             1    |             1    |                    1 |              1    |                    |                 0    |           641.36 |
| DELETE           | OaMem    |      50 |             0.9  |             0.9  |                    1 |              0.9  |                  1 |               882.56 |          1947.54 |
| NOOP             | OaMem    |      50 |             1    |             1    |                    1 |              1    |                  1 |               933.7  |          1972.8  |
| UPDATE           | OaMem    |      50 |             0.98 |             0.98 |                    1 |              0.98 |                  1 |               902.54 |           365.52 |

## Decision Policy

| method   | decision_policy   |   cases |   policy_applied |
|:---------|:------------------|--------:|-----------------:|
| OaMem    | update-slot-lock  |     200 |             0.25 |

## Notes

- `exact_accuracy` requires both operation and target memory id to match.
- `candidate_recall` is measured only for UPDATE / DELETE / NOOP.
- ADD cases have no target memory; for OaMem they usually carry an empty candidate set by design.

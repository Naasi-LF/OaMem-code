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
| OaMem    |     200 |             0.93 |             0.93 |                    1 |              0.93 |                  1 |              675.785 |          1229.55 |           1.884 |

## By Operation

| gold_operation   | method   |   cases |   judge_accuracy |   exact_accuracy |   operation_accuracy |   target_accuracy |   candidate_recall |   avg_context_tokens |   avg_api_tokens |
|:-----------------|:---------|--------:|-----------------:|-----------------:|---------------------:|------------------:|-------------------:|---------------------:|-----------------:|
| ADD              | OaMem    |      50 |             1    |             1    |                    1 |              1    |                    |                 0    |           641.54 |
| DELETE           | OaMem    |      50 |             0.82 |             0.82 |                    1 |              0.82 |                  1 |               855.9  |          1914.04 |
| NOOP             | OaMem    |      50 |             0.98 |             0.98 |                    1 |              0.98 |                  1 |               941.52 |          1992.28 |
| UPDATE           | OaMem    |      50 |             0.92 |             0.92 |                    1 |              0.92 |                  1 |               905.72 |           370.34 |

## Decision Policy

| method   | decision_policy   |   cases |   policy_applied |
|:---------|:------------------|--------:|-----------------:|
| OaMem    | update-slot-lock  |     200 |             0.25 |

## Notes

- `exact_accuracy` requires both operation and target memory id to match.
- `candidate_recall` is measured only for UPDATE / DELETE / NOOP.
- ADD cases have no target memory; for OaMem they usually carry an empty candidate set by design.

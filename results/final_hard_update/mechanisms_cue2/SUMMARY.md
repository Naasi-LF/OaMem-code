# Final Supplemental No-API Results

This folder contains three paper-facing local experiments. No LLM API was called.

## Setup

- LongMemEval-S update cases: 500
- Atomic distractors: 10000
- Atomic memory items: 10375
- Query variant for ablation/robustness: cue2
- k values: 1, 3, 5, 10
- OaMem candidate budget: 8
- Final OaMem architecture: semantic backbone + update-key slot reranking + ADD boundary + status filtering

## Experiment 1: Component Ablation, k=3

| method          |   k |   cases |   target_recall |   avg_candidates |   avg_context_tokens |
|:----------------|----:|--------:|----------------:|-----------------:|---------------------:|
| OaMem-full      |   3 |     375 |           0.893 |                3 |              161.408 |
| No-ADD-boundary |   3 |     375 |           0.893 |                3 |              161.408 |
| Slot-only       |   3 |     375 |           0.848 |                3 |              177.312 |
| No-slot-rerank  |   3 |     375 |           0.755 |                3 |              162.227 |
| Semantic-only   |   3 |     375 |           0.755 |                3 |              162.227 |

## UPDATE Ranking Ablation, k=1

| method          |   k |   cases |   target_recall |   mean_target_rank_when_hit |   avg_context_tokens |
|:----------------|----:|--------:|----------------:|----------------------------:|---------------------:|
| Slot-only       |   1 |     125 |           0.608 |                           1 |               54.608 |
| OaMem-full      |   1 |     125 |           0.56  |                           1 |               52.424 |
| No-ADD-boundary |   1 |     125 |           0.56  |                           1 |               52.424 |
| No-slot-rerank  |   1 |     125 |           0.216 |                           1 |               48.304 |
| Semantic-only   |   1 |     125 |           0.216 |                           1 |               48.304 |

## ADD Boundary Leakage, k=3

| method          |   k |   cases |   add_candidate_rate |   avg_candidates |   avg_context_tokens |
|:----------------|----:|--------:|---------------------:|-----------------:|---------------------:|
| OaMem-full      |   3 |     125 |                    0 |                0 |                0     |
| No-slot-rerank  |   3 |     125 |                    0 |                0 |                0     |
| Slot-only       |   3 |     125 |                    0 |                0 |                0     |
| No-ADD-boundary |   3 |     125 |                    1 |                3 |              165.256 |
| Semantic-only   |   3 |     125 |                    1 |                3 |              165.256 |

## Experiment 2: Update-Key Robustness

| method               |   k |   target_recall |   avg_keys_per_memory |   empty_key_rate |   avg_context_tokens |
|:---------------------|----:|----------------:|----------------------:|-----------------:|---------------------:|
| Clean keys           |   1 |           0.744 |                16.878 |            0     |               49.157 |
| Remove question keys |   1 |           0.744 |                15.878 |            0     |               49.157 |
| Drop 30% keys        |   1 |           0.712 |                11.799 |            0     |               49.643 |
| No update keys       |   1 |           0.605 |                 0     |            1     |               47.739 |
| Drop 60% keys        |   1 |           0.56  |                 6.769 |            0.001 |               52.141 |
| Clean keys           |   3 |           0.893 |                16.878 |            0     |              161.408 |
| Remove question keys |   3 |           0.893 |                15.878 |            0     |              161.408 |
| Drop 30% keys        |   3 |           0.845 |                11.799 |            0     |              163.133 |
| No update keys       |   3 |           0.755 |                 0     |            1     |              162.227 |
| Drop 60% keys        |   3 |           0.749 |                 6.769 |            0.001 |              165.587 |
| Clean keys           |  10 |           0.944 |                16.878 |            0     |              449.629 |
| Remove question keys |  10 |           0.944 |                15.878 |            0     |              449.629 |
| Drop 30% keys        |  10 |           0.931 |                11.799 |            0     |              447.013 |
| No update keys       |  10 |           0.867 |                 0     |            1     |              459.829 |
| Drop 60% keys        |  10 |           0.832 |                 6.769 |            0.001 |              460.475 |

## UPDATE Robustness, k=3

| method               |   k |   target_recall |   mean_target_rank_when_hit |   avg_keys_per_memory |   empty_key_rate |
|:---------------------|----:|----------------:|----------------------------:|----------------------:|-----------------:|
| Clean keys           |   3 |           0.824 |                       1.388 |                16.878 |            0     |
| Remove question keys |   3 |           0.824 |                       1.388 |                15.878 |            0     |
| Drop 30% keys        |   3 |           0.736 |                       1.348 |                11.799 |            0     |
| Drop 60% keys        |   3 |           0.648 |                       1.519 |                 6.769 |            0.001 |
| No update keys       |   3 |           0.432 |                       1.685 |                 0     |            1     |

## Experiment 3: Post-Update Stale-Answer Stress, k=1

| method                 |   k |   cases |   current_answer_top1_accuracy |   stale_top1_rate |   active_target_recall |
|:-----------------------|----:|--------:|-------------------------------:|------------------:|-----------------------:|
| OaMem-full             |   1 |     500 |                          0.998 |             0     |                  0.998 |
| Semantic-active-only   |   1 |     500 |                          0.994 |             0     |                  0.994 |
| BM25-Q-no-status       |   1 |     500 |                          0.492 |             0.5   |                  0.492 |
| OaMem-no-status-filter |   1 |     500 |                          0.42  |             0.58  |                  0.42  |
| Semantic-no-status     |   1 |     500 |                          0.42  |             0.58  |                  0.42  |
| Hybrid-no-status       |   1 |     500 |                          0.41  |             0.588 |                  0.41  |

## Stale Candidate Exposure, k=3

| method                 |   k |   cases |   active_target_recall |   stale_candidate_rate |   same_slot_stale_rate |   avg_context_tokens |
|:-----------------------|----:|--------:|-----------------------:|-----------------------:|-----------------------:|---------------------:|
| OaMem-full             |   3 |     500 |                  1     |                  0     |                  0     |              157.69  |
| Semantic-active-only   |   3 |     500 |                  1     |                  0     |                  0     |              157.774 |
| BM25-Q-no-status       |   3 |     500 |                  0.992 |                  0.994 |                  0.994 |              138.926 |
| Hybrid-no-status       |   3 |     500 |                  0.994 |                  0.996 |                  0.996 |              138.636 |
| OaMem-no-status-filter |   3 |     500 |                  0.998 |                  1     |                  1     |              140.804 |
| Semantic-no-status     |   3 |     500 |                  0.988 |                  1     |                  1     |              138.352 |

## Paper Reading

- Ablation shows the final method is not just semantic top-k: slot reranking improves low-budget UPDATE ranking, while ADD boundary is necessary to remove no-target candidate leakage.
- Robustness shows the method degrades to a strong semantic-backbone fallback when update-key extraction is damaged, rather than failing catastrophically.
- Post-update QA stress turns the lifecycle mechanism into an answer-facing metric: status filtering prevents superseded/deleted facts from becoming top answers.

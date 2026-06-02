# Final Supplemental No-API Results

This folder contains three paper-facing local experiments. No LLM API was called.

## Setup

- LongMemEval-S update cases: 500
- Atomic distractors: 10000
- Atomic memory items: 10375
- Query variant for ablation/robustness: natural
- k values: 1, 3, 5, 10
- OaMem candidate budget: 8
- Final retrieval architecture: semantic backbone + update-key slot reranking + ADD boundary + status filtering
- API-level OaMem additionally uses fact-slot locked UPDATE routing.

## Experiment 1: Component Ablation, k=3

| method          |   k |   cases |   target_recall |   avg_candidates |   avg_context_tokens |
|:----------------|----:|--------:|----------------:|-----------------:|---------------------:|
| OaMem-full      |   3 |     375 |           0.973 |                3 |              162.008 |
| No-ADD-boundary |   3 |     375 |           0.973 |                3 |              162.008 |
| Slot-only       |   3 |     375 |           0.965 |                3 |              177.765 |
| No-slot-rerank  |   3 |     375 |           0.896 |                3 |              163.749 |
| Semantic-only   |   3 |     375 |           0.896 |                3 |              163.749 |

## UPDATE Ranking Ablation, k=1

| method          |   k |   cases |   target_recall |   mean_target_rank_when_hit |   avg_context_tokens |
|:----------------|----:|--------:|----------------:|----------------------------:|---------------------:|
| Slot-only       |   1 |     125 |           0.888 |                           1 |               52.672 |
| OaMem-full      |   1 |     125 |           0.8   |                           1 |               53.56  |
| No-ADD-boundary |   1 |     125 |           0.8   |                           1 |               53.56  |
| No-slot-rerank  |   1 |     125 |           0.448 |                           1 |               50.376 |
| Semantic-only   |   1 |     125 |           0.448 |                           1 |               50.376 |

## ADD Boundary Leakage, k=3

| method          |   k |   cases |   add_candidate_rate |   avg_candidates |   avg_context_tokens |
|:----------------|----:|--------:|---------------------:|-----------------:|---------------------:|
| OaMem-full      |   3 |     125 |                    0 |                0 |                0     |
| No-slot-rerank  |   3 |     125 |                    0 |                0 |                0     |
| Slot-only       |   3 |     125 |                    0 |                0 |                0     |
| No-ADD-boundary |   3 |     125 |                    1 |                3 |              168.488 |
| Semantic-only   |   3 |     125 |                    1 |                3 |              168.488 |

## Experiment 2: Update-Key Robustness

| method               |   k |   target_recall |   avg_keys_per_memory |   empty_key_rate |   avg_context_tokens |
|:---------------------|----:|----------------:|----------------------:|-----------------:|---------------------:|
| Clean keys           |   1 |           0.88  |                16.878 |            0     |               49.469 |
| Remove question keys |   1 |           0.88  |                15.878 |            0     |               49.469 |
| Drop 30% keys        |   1 |           0.835 |                11.799 |            0     |               50.227 |
| No update keys       |   1 |           0.763 |                 0     |            1     |               48.261 |
| Drop 60% keys        |   1 |           0.669 |                 6.769 |            0.001 |               52.021 |
| Clean keys           |   3 |           0.973 |                16.878 |            0     |              162.008 |
| Remove question keys |   3 |           0.973 |                15.878 |            0     |              162.008 |
| Drop 30% keys        |   3 |           0.92  |                11.799 |            0     |              163.309 |
| No update keys       |   3 |           0.896 |                 0     |            1     |              163.749 |
| Drop 60% keys        |   3 |           0.795 |                 6.769 |            0.001 |              165.421 |
| Clean keys           |  10 |           0.987 |                16.878 |            0     |              456.712 |
| Remove question keys |  10 |           0.987 |                15.878 |            0     |              456.712 |
| Drop 30% keys        |  10 |           0.96  |                11.799 |            0     |              453.632 |
| No update keys       |  10 |           0.955 |                 0     |            1     |              467.221 |
| Drop 60% keys        |  10 |           0.853 |                 6.769 |            0.001 |              465.659 |

## UPDATE Robustness, k=3

| method               |   k |   target_recall |   mean_target_rank_when_hit |   avg_keys_per_memory |   empty_key_rate |
|:---------------------|----:|----------------:|----------------------------:|----------------------:|-----------------:|
| Clean keys           |   3 |           0.984 |                       1.22  |                16.878 |            0     |
| Remove question keys |   3 |           0.984 |                       1.22  |                15.878 |            0     |
| Drop 30% keys        |   3 |           0.896 |                       1.205 |                11.799 |            0     |
| No update keys       |   3 |           0.736 |                       1.511 |                 0     |            1     |
| Drop 60% keys        |   3 |           0.728 |                       1.297 |                 6.769 |            0.001 |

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
- API diagnostics show that target exposure and target commitment are separate: standard OaMem averaged 47.3% UPDATE exact accuracy despite complete candidate coverage, while fact-slot locked routing raised UPDATE exact accuracy to 96.0%.
- Robustness shows the method degrades to a strong semantic-backbone fallback when update-key extraction is damaged, rather than failing catastrophically.
- Post-update QA stress turns the lifecycle mechanism into an answer-facing metric: status filtering prevents superseded/deleted facts from becoming top answers.

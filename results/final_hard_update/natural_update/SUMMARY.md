# Natural Update Retrieval Suite

This no-API suite tests whether OaMem remains useful when the update query is no longer an exact copy of the original personal question.

## Setup

- Seeds: 11, 23, 41, 61, 67
- Cases per seed: 500
- Atomic distractors: 10000
- Hard negatives per case: 2
- Query variants: exact_question, cue5, cue2, natural, answer_only
- Methods: Raw RAG, Mem0, MemGPT, Zep, LangMem, OaMem
- k values: 1, 3, 5, 10

## Overall, k=3

| query_variant   | method   |   target_recall |   avg_candidates |   avg_context_tokens |   mean_target_rank_when_hit |
|:----------------|:---------|----------------:|-----------------:|---------------------:|----------------------------:|
| answer_only     | MemGPT   |           0.255 |                3 |              146.293 |                       1.243 |
| answer_only     | Mem0     |           0.252 |                3 |              158.257 |                       1.23  |
| answer_only     | OaMem    |           0.244 |                3 |              159.649 |                       1.422 |
| answer_only     | LangMem  |           0.225 |                3 |              187.349 |                       1.32  |
| answer_only     | Zep      |           0.18  |                3 |              313.299 |                       1.244 |
| answer_only     | Raw RAG  |           0.041 |                3 |             1614.77  |                       1.418 |
| cue2            | OaMem    |           0.879 |                3 |              156.802 |                       1.206 |
| cue2            | Zep      |           0.784 |                3 |              250.795 |                       1.353 |
| cue2            | LangMem  |           0.777 |                3 |              168.661 |                       1.326 |
| cue2            | MemGPT   |           0.732 |                3 |              145.702 |                       1.262 |
| cue2            | Mem0     |           0.73  |                3 |              157.3   |                       1.282 |
| cue2            | Raw RAG  |           0.055 |                3 |             1901.27  |                       1.531 |
| cue5            | OaMem    |           0.997 |                3 |              164.94  |                       1.036 |
| cue5            | Zep      |           0.978 |                3 |              245.786 |                       1.089 |
| cue5            | MemGPT   |           0.965 |                3 |              152.138 |                       1.123 |
| cue5            | Mem0     |           0.96  |                3 |              165.703 |                       1.121 |
| cue5            | LangMem  |           0.889 |                3 |              170.643 |                       1.337 |
| cue5            | Raw RAG  |           0.187 |                3 |             2277.99  |                       1.567 |
| exact_question  | OaMem    |           1     |                3 |              159.487 |                       1.001 |
| exact_question  | Mem0     |           0.996 |                3 |              159.155 |                       1.057 |
| exact_question  | MemGPT   |           0.996 |                3 |              144.266 |                       1.055 |
| exact_question  | Zep      |           0.955 |                3 |              252.454 |                       1.124 |
| exact_question  | LangMem  |           0.867 |                3 |              165.033 |                       1.372 |
| exact_question  | Raw RAG  |           0.268 |                3 |             2397.19  |                       1.519 |
| natural         | OaMem    |           0.959 |                3 |              159.73  |                       1.112 |
| natural         | Zep      |           0.898 |                3 |              244.73  |                       1.202 |
| natural         | MemGPT   |           0.888 |                3 |              147.881 |                       1.196 |
| natural         | Mem0     |           0.881 |                3 |              160.341 |                       1.189 |
| natural         | LangMem  |           0.818 |                3 |              165.813 |                       1.353 |
| natural         | Raw RAG  |           0.096 |                3 |             2087.44  |                       1.586 |

## UPDATE, k=3

| query_variant   | method   |   target_recall |   avg_context_tokens |   mean_target_rank_when_hit |
|:----------------|:---------|----------------:|---------------------:|----------------------------:|
| answer_only     | LangMem  |           0.035 |              175.917 |                       2.121 |
| answer_only     | Zep      |           0.014 |              223.389 |                       2.5   |
| answer_only     | Mem0     |           0.013 |              160.965 |                       2.667 |
| answer_only     | MemGPT   |           0.013 |              155.843 |                       2.667 |
| answer_only     | OaMem    |           0.005 |              169.89  |                       2     |
| answer_only     | Raw RAG  |           0     |             2148.55  |                             |
| cue2            | OaMem    |           0.802 |              159.725 |                       1.392 |
| cue2            | LangMem  |           0.582 |              168.002 |                       1.573 |
| cue2            | Zep      |           0.55  |              229.277 |                       1.753 |
| cue2            | Mem0     |           0.402 |              159.938 |                       1.719 |
| cue2            | MemGPT   |           0.402 |              149.2   |                       1.664 |
| cue2            | Raw RAG  |           0.005 |             1944.31  |                       2.333 |
| cue5            | OaMem    |           0.998 |              166.962 |                       1.066 |
| cue5            | Zep      |           0.954 |              234.702 |                       1.218 |
| cue5            | MemGPT   |           0.906 |              154.555 |                       1.327 |
| cue5            | Mem0     |           0.893 |              168.123 |                       1.328 |
| cue5            | LangMem  |           0.819 |              172.906 |                       1.517 |
| cue5            | Raw RAG  |           0.107 |             2291.7   |                       1.655 |
| exact_question  | OaMem    |           1     |              164.901 |                       1     |
| exact_question  | Mem0     |           0.989 |              164.294 |                       1.168 |
| exact_question  | MemGPT   |           0.989 |              149.317 |                       1.16  |
| exact_question  | Zep      |           0.968 |              248.174 |                       1.137 |
| exact_question  | LangMem  |           0.819 |              170.218 |                       1.53  |
| exact_question  | Raw RAG  |           0.166 |             2465.65  |                       1.706 |
| natural         | OaMem    |           0.962 |              161.826 |                       1.216 |
| natural         | Zep      |           0.802 |              234.067 |                       1.365 |
| natural         | MemGPT   |           0.728 |              150.675 |                       1.483 |
| natural         | Mem0     |           0.706 |              162.261 |                       1.468 |
| natural         | LangMem  |           0.683 |              167.976 |                       1.55  |
| natural         | Raw RAG  |           0.037 |             2112.48  |                       1.961 |

## ADD Leakage, k=3

| query_variant   | method   |   add_candidate_rate |   avg_candidates |   avg_context_tokens |
|:----------------|:---------|---------------------:|-----------------:|---------------------:|
| answer_only     | OaMem    |                    0 |                0 |                0     |
| answer_only     | MemGPT   |                    1 |                3 |              143.346 |
| answer_only     | Mem0     |                    1 |                3 |              158.645 |
| answer_only     | LangMem  |                    1 |                3 |              169.027 |
| answer_only     | Zep      |                    1 |                3 |              305.37  |
| answer_only     | Raw RAG  |                    1 |                3 |             1897.08  |
| cue2            | OaMem    |                    0 |                0 |                0     |
| cue2            | MemGPT   |                    1 |                3 |              151.008 |
| cue2            | Mem0     |                    1 |                3 |              163.803 |
| cue2            | LangMem  |                    1 |                3 |              164.118 |
| cue2            | Zep      |                    1 |                3 |              276.973 |
| cue2            | Raw RAG  |                    1 |                3 |             1919.75  |
| cue5            | OaMem    |                    0 |                0 |                0     |
| cue5            | MemGPT   |                    1 |                3 |              158.984 |
| cue5            | LangMem  |                    1 |                3 |              164.685 |
| cue5            | Mem0     |                    1 |                3 |              173.398 |
| cue5            | Zep      |                    1 |                3 |              272.803 |
| cue5            | Raw RAG  |                    1 |                3 |             2247.36  |
| exact_question  | OaMem    |                    0 |                0 |                0     |
| exact_question  | MemGPT   |                    1 |                3 |              147.818 |
| exact_question  | LangMem  |                    1 |                3 |              154.875 |
| exact_question  | Mem0     |                    1 |                3 |              163.326 |
| exact_question  | Zep      |                    1 |                3 |              271.808 |
| exact_question  | Raw RAG  |                    1 |                3 |             2461.27  |
| natural         | OaMem    |                    0 |                0 |                0     |
| natural         | MemGPT   |                    1 |                3 |              153.893 |
| natural         | LangMem  |                    1 |                3 |              160.117 |
| natural         | Mem0     |                    1 |                3 |              167.274 |
| natural         | Zep      |                    1 |                3 |              274.006 |
| natural         | Raw RAG  |                    1 |                3 |             2042.16  |

## Ranking Time

| query_variant   | method   |   rank_total_s_mean |   rank_ms_per_case_mean |
|:----------------|:---------|--------------------:|------------------------:|
| answer_only     | LangMem  |               3.009 |                   6.018 |
| answer_only     | Mem0     |               0.574 |                   1.148 |
| answer_only     | MemGPT   |               0.542 |                   1.085 |
| answer_only     | OaMem    |               0.648 |                   1.297 |
| answer_only     | Raw RAG  |              10.673 |                  21.345 |
| answer_only     | Zep      |               4.069 |                   8.139 |
| cue2            | LangMem  |               3.088 |                   6.176 |
| cue2            | Mem0     |               0.579 |                   1.157 |
| cue2            | MemGPT   |               0.543 |                   1.086 |
| cue2            | OaMem    |               0.663 |                   1.325 |
| cue2            | Raw RAG  |              10.706 |                  21.411 |
| cue2            | Zep      |               4.195 |                   8.389 |
| cue5            | LangMem  |               3.269 |                   6.538 |
| cue5            | Mem0     |               0.579 |                   1.157 |
| cue5            | MemGPT   |               0.552 |                   1.103 |
| cue5            | OaMem    |               0.67  |                   1.341 |
| cue5            | Raw RAG  |              10.781 |                  21.563 |
| cue5            | Zep      |               4.295 |                   8.591 |
| exact_question  | LangMem  |               3.634 |                   7.268 |
| exact_question  | Mem0     |               0.585 |                   1.17  |
| exact_question  | MemGPT   |               0.55  |                   1.1   |
| exact_question  | OaMem    |               0.682 |                   1.363 |
| exact_question  | Raw RAG  |              10.882 |                  21.763 |
| exact_question  | Zep      |               4.759 |                   9.518 |
| natural         | LangMem  |               3.282 |                   6.564 |
| natural         | Mem0     |               0.582 |                   1.164 |
| natural         | MemGPT   |               0.548 |                   1.095 |
| natural         | OaMem    |               0.667 |                   1.334 |
| natural         | Raw RAG  |              10.856 |                  21.712 |
| natural         | Zep      |               4.377 |                   8.754 |

## Reading

- `exact_question` is the old controlled setting and should be treated as an oracle-slot mechanism check.
- `cue2` and `natural` are better candidates for the main hard-update retrieval table.
- `answer_only` is intentionally harsh: it tests whether answer similarity alone can recover the update target.

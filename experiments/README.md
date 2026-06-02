# Experiments

Only three scripts are paper-facing entrypoints:

- `natural_update_suite.py`: final hard-update retrieval suite with non-oracle update queries.
- `mechanisms_suite.py`: ablations, key-damage checks, ADD leakage and lifecycle stress tests.
- `api_suite.py`: DeepSeek V4 Flash operation-target decision experiments.
  Use `--decision-policy update-slot-lock` for the final paper-facing OaMem API row; the standard policy is kept as the controller-drift diagnostic.

Shared helper modules kept because the final entrypoints import them:

- `data_core.py`
- `oamem_core.py`
- `baselines.py`
- `structured.py`
- `stress.py`
- `update_cases.py`
- `mem0_like.py`
- `llm_judge.py`
- `hybrid_pool.py`
- `lifecycle.py`
- `reporting.py`

Removed from the clean tree:

- `no_api_suite.py`: superseded exact-question/LOCOMO suite.
- `locomo.py`: LOCOMO supplement code, not used by the current manuscript.
- `pressure.py`: old architecture pressure test, superseded by the final mechanism checks.

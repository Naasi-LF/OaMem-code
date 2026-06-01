from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from data_core import UpdateCase
from structured import StructuredMemory, infer_operation, structured_query


GENERIC_SLOT_TERMS = {
    "about",
    "answer",
    "archive",
    "current",
    "detail",
    "fact",
    "memory",
    "note",
    "personal",
    "question",
    "stored",
    "user",
    "users",
}


def update_key_allowed(key: str) -> bool:
    if key.startswith("tag:"):
        return False
    if key.startswith("question:"):
        return True
    if not key.startswith("slot:"):
        return False
    body = key.removeprefix("slot:")
    parts = body.split("_")
    return not any(part in GENERIC_SLOT_TERMS for part in parts)


def update_key_weight(key: str) -> float:
    if key.startswith("question:"):
        return 10.0
    if "_" in key:
        return 2.0
    return 0.35


def canonical_update_keys(keys: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(key for key in keys if update_key_allowed(key))


def build_slot_index(memories: list[StructuredMemory]) -> dict[str, list[int]]:
    index: dict[str, list[int]] = defaultdict(list)
    for idx, memory in enumerate(memories):
        if memory.status != "active":
            continue
        for key in canonical_update_keys(memory.update_keys):
            index[key].append(idx)
    return index


def slot_scores(index: dict[str, list[int]], case: UpdateCase) -> Counter[int]:
    query = structured_query(case.new_memory)
    scores: Counter[int] = Counter()
    if query["operation"] == "ADD":
        return scores
    for key in canonical_update_keys(query["update_keys"]):
        weight = update_key_weight(key)
        for idx in index.get(key, ()):
            scores[idx] += weight
    return scores


def rank_slot_only(
    memories: list[StructuredMemory],
    update_cases: list[UpdateCase],
    limit: int,
) -> list[np.ndarray]:
    index = build_slot_index(memories)
    rankings: list[np.ndarray] = []
    for case in update_cases:
        scores = slot_scores(index, case)
        rankings.append(np.array([idx for idx, _score in scores.most_common(limit)], dtype=np.int64))
    return rankings


def rank_oamem(
    memories: list[StructuredMemory],
    update_cases: list[UpdateCase],
    semantic_rankings: list[np.ndarray],
    limit: int,
    *,
    max_candidates: int | None = None,
) -> list[np.ndarray]:
    """Canonical OaMem retrieval.

    OaMem keeps semantic retrieval as the backbone, uses update keys as a
    lightweight fact-slot reranking signal, suppresses old candidates for ADD,
    and filters non-active memories before ranking.
    """
    index = build_slot_index(memories)
    rankings: list[np.ndarray] = []
    for case, semantic_rank in zip(update_cases, semantic_rankings):
        operation = infer_operation(case.new_memory)
        if operation == "ADD":
            rankings.append(np.array([], dtype=np.int64))
            continue

        current_slot_scores = slot_scores(index, case)
        max_slot = max(current_slot_scores.values(), default=0.0)
        slot_weight = 1.20 if operation in {"UPDATE", "DELETE"} else 0.80

        scores: Counter[int] = Counter()
        pool: set[int] = set()
        for rank, idx in enumerate(semantic_rank[:limit], start=1):
            item = int(idx)
            if memories[item].status != "active":
                continue
            pool.add(item)
            scores[item] += 1.0 / rank
        for idx in current_slot_scores:
            item = int(idx)
            if memories[item].status != "active":
                continue
            pool.add(item)

        for item in pool:
            if max_slot > 0:
                scores[item] += slot_weight * (current_slot_scores.get(item, 0.0) / max_slot)

        keep = limit if max_candidates is None else min(limit, max_candidates)
        rankings.append(np.array([idx for idx, _score in scores.most_common(keep)], dtype=np.int64))
    return rankings

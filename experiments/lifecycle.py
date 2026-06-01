from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from data_core import UpdateCase, approx_tokens, load_longmemeval, new_memory_for_operation, select_balanced_cases
from structured import (
    StructuredMemory,
    rank_structured_adaptive,
    rank_structured_index,
    structured_memory,
    vector_rank_structured,
)
from update_cases import answer_type, build_answer_buckets, choose_same_type_answer, unique_merge


def build_lifecycle_store(base_cases, total_cases: int, distractors: int, seed: int):
    rng = random.Random(seed)
    buckets = build_answer_buckets(base_cases)
    selectable = [
        case
        for case in base_cases
        if case.answer and answer_type(case.question, case.answer) in buckets
    ]
    selected = select_balanced_cases(selectable, total_cases, seed)
    selected_ids = {case.query_id for case in selected}

    memories: list[StructuredMemory] = []
    update_cases: list[UpdateCase] = []
    for i, case in enumerate(selected):
        old_answer = choose_same_type_answer(case, buckets, rng)
        deleted_answer = choose_same_type_answer(case, buckets, rng)
        active_id = f"life_{i:04d}_active"
        old_id = f"life_{i:04d}_superseded"
        deleted_id = f"life_{i:04d}_deleted"

        memories.append(structured_memory(active_id, case.question, case.answer, status="active"))
        memories.append(structured_memory(old_id, case.question, old_answer, status="superseded"))
        memories.append(structured_memory(deleted_id, case.question, deleted_answer, status="deleted"))
        update_cases.append(
            UpdateCase(
                case_id=f"life_{i:04d}",
                source_query_id=case.query_id,
                source_question_type=case.question_type,
                new_memory=new_memory_for_operation("NOOP", case.question, case.answer),
                gold_operation="NOOP",
                gold_target_id=active_id,
                gold_target_text=memories[-3].text,
                question=case.question,
                gold_answer=case.answer,
            )
        )

    distractor_pool = [case for case in base_cases if case.query_id not in selected_ids and case.answer]
    rng.shuffle(distractor_pool)
    for j, case in enumerate(distractor_pool[:distractors]):
        memories.append(structured_memory(f"life_distractor_{j:04d}_{case.query_id}", case.question, case.answer))
    rng.shuffle(memories)
    return memories, update_cases


def all_active(memories: list[StructuredMemory]) -> list[StructuredMemory]:
    return [replace(memory, status="active") for memory in memories]


def active_only_vector_rankings(memories: list[StructuredMemory], update_cases: list[UpdateCase], limit: int) -> list[np.ndarray]:
    active_pairs = [(idx, memory) for idx, memory in enumerate(memories) if memory.status == "active"]
    original_indices = [idx for idx, _memory in active_pairs]
    active_memories = [memory for _idx, memory in active_pairs]
    active_rankings = vector_rank_structured(active_memories, update_cases, min(limit, len(active_memories)))
    mapped: list[np.ndarray] = []
    for ranking in active_rankings:
        mapped.append(np.array([original_indices[int(idx)] for idx in ranking], dtype=np.int64))
    return mapped


def active_only_structured_rankings(memories: list[StructuredMemory], update_cases: list[UpdateCase], limit: int) -> list[np.ndarray]:
    return rank_structured_index(memories, update_cases, limit)


def evaluate(memories: list[StructuredMemory], update_cases: list[UpdateCase], rankings_by_method: dict[str, list[np.ndarray]], k: int):
    memory_ids = [memory.memory_id for memory in memories]
    status_by_id = {memory.memory_id: memory.status for memory in memories}
    text_tokens = np.array([approx_tokens(memory.text) for memory in memories], dtype=float)
    target_keys = {
        case.gold_target_id: set(next(memory.update_keys for memory in memories if memory.memory_id == case.gold_target_id))
        for case in update_cases
    }
    rows: list[dict] = []
    for method, rankings in rankings_by_method.items():
        target_hits: list[float] = []
        stale_candidate: list[float] = []
        stale_top1: list[float] = []
        same_slot_stale: list[float] = []
        candidate_counts: list[int] = []
        token_costs: list[float] = []
        for i, case in enumerate(update_cases):
            retrieved = [int(x) for x in rankings[i][:k]]
            unique = list(dict.fromkeys(retrieved))
            ids = [memory_ids[idx] for idx in unique]
            statuses = [status_by_id[memory_id] for memory_id in ids]
            target_hits.append(float(case.gold_target_id in set(ids)))
            stale_candidate.append(float(any(status != "active" for status in statuses)))
            stale_top1.append(float(bool(statuses) and statuses[0] != "active"))
            candidate_counts.append(len(unique))
            token_costs.append(float(text_tokens[unique].sum()) if unique else 0.0)
            target_key_set = target_keys[case.gold_target_id]
            stale_same_slot = False
            for idx in unique:
                memory = memories[idx]
                if memory.status != "active" and target_key_set & set(memory.update_keys):
                    stale_same_slot = True
                    break
            same_slot_stale.append(float(stale_same_slot))
        rows.append(
            {
                "method": method,
                "cases": len(update_cases),
                "active_target_recall": float(np.mean(target_hits)),
                "stale_candidate_rate": float(np.mean(stale_candidate)),
                "stale_top1_rate": float(np.mean(stale_top1)),
                "same_slot_stale_rate": float(np.mean(same_slot_stale)),
                "avg_candidates": float(np.mean(candidate_counts)),
                "avg_context_tokens": float(np.mean(token_costs)),
            }
        )
    return pd.DataFrame(rows)


def active_slot_violations(memories: list[StructuredMemory]) -> int:
    counts: Counter[str] = Counter()
    for memory in memories:
        if memory.status != "active":
            continue
        question_keys = [key for key in memory.update_keys if key.startswith("question:")]
        slot_key = question_keys[0] if question_keys else "|".join(memory.update_keys[:4])
        counts[slot_key] += 1
    return sum(1 for value in counts.values() if value > 1)


def run(args) -> tuple[pd.DataFrame, dict]:
    _raw_docs, base_cases = load_longmemeval(args.data_path, 0, args.doc_char_limit)
    memories, update_cases = build_lifecycle_store(base_cases, args.cases, args.distractors, args.seed)
    limit = min(max(args.k * 4, args.adaptive_budget * 2), len(memories))

    status_structured = active_only_structured_rankings(memories, update_cases, limit)
    status_vector = active_only_vector_rankings(memories, update_cases, limit)
    status_adaptive = rank_structured_adaptive(status_vector, status_structured, update_cases, args.adaptive_budget)

    no_status_memories = all_active(memories)
    no_status_structured = rank_structured_index(no_status_memories, update_cases, limit)
    no_status_vector = vector_rank_structured(no_status_memories, update_cases, limit)
    no_status_adaptive = rank_structured_adaptive(no_status_vector, no_status_structured, update_cases, args.adaptive_budget)

    rankings = {
        "Status-aware-structured": status_structured,
        "Status-aware-vector-active": status_vector,
        "Status-aware-adaptive": status_adaptive,
        "No-status-structured": no_status_structured,
        "No-status-vector": no_status_vector,
        "No-status-fixed-union": [unique_merge(s, v) for s, v in zip(no_status_structured, no_status_vector)],
        "No-status-adaptive": no_status_adaptive,
    }
    summary = evaluate(memories, update_cases, rankings, args.k)
    metadata = {
        "cases": args.cases,
        "distractors": args.distractors,
        "k": args.k,
        "adaptive_budget": args.adaptive_budget,
        "active_slot_violations_status_aware": active_slot_violations(memories),
        "active_slot_violations_no_status": active_slot_violations(no_status_memories),
    }
    return summary, metadata


def write_report(path: Path, summary: pd.DataFrame, metadata: dict) -> None:
    local = summary.copy()
    for col in [
        "active_target_recall",
        "stale_candidate_rate",
        "stale_top1_rate",
        "same_slot_stale_rate",
        "avg_candidates",
        "avg_context_tokens",
    ]:
        local[col] = local[col].map(lambda x: f"{x:.3f}")
    lines = [
        "# Status Lifecycle Stress Test",
        "",
        "This stress test creates active, superseded, and deleted versions of the same fact slot.",
        "",
        "## Setup",
        "",
        f"- Cases: {metadata['cases']}",
        f"- Distractors: {metadata['distractors']}",
        f"- k: {metadata['k']}",
        f"- Adaptive budget: {metadata['adaptive_budget']}",
        f"- Active-slot violations with status: {metadata['active_slot_violations_status_aware']}",
        f"- Active-slot violations without status: {metadata['active_slot_violations_no_status']}",
        "",
        "## Results",
        "",
        local.sort_values(["stale_candidate_rate", "active_target_recall"], ascending=[True, False]).to_markdown(index=False),
        "",
        "## Notes",
        "",
        "- `stale_candidate_rate` means at least one superseded/deleted memory appears in the retrieved candidate set.",
        "- `same_slot_stale_rate` is stricter: the stale candidate shares the target fact slot.",
        "- Status-aware methods should keep stale leakage near zero while preserving active target recall.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/longmemeval_s_cleaned.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/scratch/status_lifecycle"))
    parser.add_argument("--cases", type=int, default=160)
    parser.add_argument("--distractors", type=int, default=800)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--adaptive-budget", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary, metadata = run(args)
    summary.to_csv(args.output_dir / "status_lifecycle_summary.csv", index=False)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(args.output_dir / "status_lifecycle_report.md", summary, metadata)
    print(summary.to_string(index=False))
    print(f"Wrote {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

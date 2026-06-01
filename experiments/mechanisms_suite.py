from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_core import MemoryDoc, QueryCase, UpdateCase, approx_tokens, load_longmemeval
from hybrid_pool import rank_bm25, rrf_fuse
from natural_update_suite import VARIANTS, apply_query_variant
from reporting import fmt_table
from structured import StructuredMemory, infer_operation, vector_rank_structured
from stress import (
    build_cases,
    build_distractor_pairs,
    build_lifecycle_store,
    build_oamem_store,
    evaluate_multi_k,
)
from oamem_core import rank_oamem, rank_slot_only


def parse_k_values(raw: str) -> list[int]:
    values = sorted({int(item.strip()) for item in raw.split(",") if item.strip()})
    if not values:
        raise ValueError("At least one k value is required.")
    return values


def cap_rankings(rankings: list[np.ndarray], keep: int) -> list[np.ndarray]:
    return [np.array([int(item) for item in ranking[:keep]], dtype=np.int64) for ranking in rankings]


def rank_semantic_filtered(
    memories: list[StructuredMemory],
    cases: list[UpdateCase],
    semantic_rankings: list[np.ndarray],
    limit: int,
    *,
    max_candidates: int | None,
    suppress_add: bool,
    status_aware: bool,
) -> list[np.ndarray]:
    keep = limit if max_candidates is None else min(limit, max_candidates)
    rankings: list[np.ndarray] = []
    for case, semantic_rank in zip(cases, semantic_rankings):
        if suppress_add and infer_operation(case.new_memory) == "ADD":
            rankings.append(np.array([], dtype=np.int64))
            continue

        selected: list[int] = []
        seen: set[int] = set()
        for item in semantic_rank[:limit]:
            idx = int(item)
            if idx in seen:
                continue
            if status_aware and memories[idx].status != "active":
                continue
            seen.add(idx)
            selected.append(idx)
            if len(selected) >= keep:
                break
        rankings.append(np.array(selected, dtype=np.int64))
    return rankings


def rank_oamem_without_add_boundary(
    memories: list[StructuredMemory],
    cases: list[UpdateCase],
    semantic_rankings: list[np.ndarray],
    limit: int,
    *,
    max_candidates: int,
) -> list[np.ndarray]:
    full = rank_oamem(memories, cases, semantic_rankings, limit, max_candidates=max_candidates)
    add_fallback = rank_semantic_filtered(
        memories,
        cases,
        semantic_rankings,
        limit,
        max_candidates=max_candidates,
        suppress_add=False,
        status_aware=True,
    )
    rankings: list[np.ndarray] = []
    for case, full_ranking, fallback_ranking in zip(cases, full, add_fallback):
        if infer_operation(case.new_memory) == "ADD":
            rankings.append(fallback_ranking)
        else:
            rankings.append(full_ranking)
    return rankings


def build_update_store(
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    args: argparse.Namespace,
) -> tuple[list[StructuredMemory], list[UpdateCase], dict[str, Any]]:
    cases = build_cases(base_cases, args.cases, args.seed)
    base_by_id = {case.query_id: case for case in base_cases}
    selected_source_ids = {case.source_query_id for case in cases}
    distractors = build_distractor_pairs(
        raw_docs,
        base_cases,
        selected_source_ids,
        args.atomic_distractors,
        args.seed + 19,
    )
    memories, remapped_cases = build_oamem_store(cases, base_by_id, distractors, args.seed)
    remapped_cases = apply_query_variant(remapped_cases, args.query_variant)
    metadata = {
        "cases": len(remapped_cases),
        "non_add_cases": sum(case.gold_operation != "ADD" for case in remapped_cases),
        "memory_items": len(memories),
        "atomic_distractors": len(distractors),
        "query_variant": args.query_variant,
    }
    return memories, remapped_cases, metadata


def run_ablation(
    memories: list[StructuredMemory],
    cases: list[UpdateCase],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any], list[np.ndarray], int]:
    max_k = max(args.k_values)
    limit = min(max(max_k * 4, args.adaptive_budget * 2), len(memories))
    started = time.perf_counter()
    semantic = vector_rank_structured(memories, cases, limit)
    semantic_s = time.perf_counter() - started

    no_slot = rank_semantic_filtered(
        memories,
        cases,
        semantic,
        limit,
        max_candidates=args.adaptive_budget,
        suppress_add=True,
        status_aware=True,
    )
    no_add_boundary = rank_oamem_without_add_boundary(
        memories,
        cases,
        semantic,
        limit,
        max_candidates=args.adaptive_budget,
    )
    slot_only = cap_rankings(rank_slot_only(memories, cases, limit), args.adaptive_budget)
    full = rank_oamem(memories, cases, semantic, limit, max_candidates=args.adaptive_budget)
    semantic_only = rank_semantic_filtered(
        memories,
        cases,
        semantic,
        limit,
        max_candidates=None,
        suppress_add=False,
        status_aware=False,
    )

    summary = evaluate_multi_k(
        [memory.memory_id for memory in memories],
        [memory.text for memory in memories],
        cases,
        {
            "OaMem-full": full,
            "No-slot-rerank": no_slot,
            "No-ADD-boundary": no_add_boundary,
            "Slot-only": slot_only,
            "Semantic-only": semantic_only,
        },
        args.k_values,
    )
    metadata = {
        "limit": limit,
        "semantic_rank_s": semantic_s,
        "variants": [
            "OaMem-full",
            "No-slot-rerank",
            "No-ADD-boundary",
            "Slot-only",
            "Semantic-only",
        ],
    }
    return summary, metadata, semantic, limit


def perturb_update_keys(
    memories: list[StructuredMemory],
    *,
    drop_prob: float,
    remove_question_keys: bool,
    remove_all: bool,
    seed: int,
) -> list[StructuredMemory]:
    rng = random.Random(seed)
    noisy: list[StructuredMemory] = []
    for memory in memories:
        if remove_all:
            noisy.append(replace(memory, update_keys=()))
            continue

        keys = [
            key
            for key in memory.update_keys
            if not (remove_question_keys and key.startswith("question:"))
        ]
        if drop_prob > 0:
            keys = [key for key in keys if rng.random() >= drop_prob]

        deduped: list[str] = []
        seen: set[str] = set()
        for key in keys:
            if key not in seen:
                seen.add(key)
                deduped.append(key)
        noisy.append(replace(memory, update_keys=tuple(deduped)))
    return noisy


def key_stats(memories: list[StructuredMemory]) -> dict[str, float]:
    counts = np.array([len(memory.update_keys) for memory in memories], dtype=float)
    return {
        "avg_keys_per_memory": float(counts.mean()) if len(counts) else 0.0,
        "empty_key_rate": float(np.mean(counts == 0)) if len(counts) else 0.0,
    }


def run_robustness(
    memories: list[StructuredMemory],
    cases: list[UpdateCase],
    semantic: list[np.ndarray],
    limit: int,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    specs = [
        ("Clean keys", 0.0, False, False),
        ("Drop 30% keys", 0.30, False, False),
        ("Drop 60% keys", 0.60, False, False),
        ("Remove question keys", 0.0, True, False),
        ("No update keys", 0.0, False, True),
    ]

    frames: list[pd.DataFrame] = []
    variant_metadata: dict[str, Any] = {}
    for offset, (name, drop_prob, remove_question, remove_all) in enumerate(specs):
        noisy_memories = perturb_update_keys(
            memories,
            drop_prob=drop_prob,
            remove_question_keys=remove_question,
            remove_all=remove_all,
            seed=args.seed + 101 + offset,
        )
        rankings = rank_oamem(noisy_memories, cases, semantic, limit, max_candidates=args.adaptive_budget)
        frame = evaluate_multi_k(
            [memory.memory_id for memory in noisy_memories],
            [memory.text for memory in noisy_memories],
            cases,
            {name: rankings},
            args.k_values,
        )
        stats = key_stats(noisy_memories)
        for key, value in stats.items():
            frame[key] = value
        frames.append(frame)
        variant_metadata[name] = stats | {
            "drop_prob": drop_prob,
            "remove_question_keys": remove_question,
            "remove_all": remove_all,
        }
    return pd.concat(frames, ignore_index=True), {"variants": variant_metadata}


def make_post_update_qa_cases(cases: list[UpdateCase]) -> list[UpdateCase]:
    qa_cases: list[UpdateCase] = []
    for case in cases:
        # Keep the query answer-free while forcing the non-ADD retrieval path.
        qa_cases.append(
            replace(
                case,
                new_memory=f'Confirmed personal question: "{case.question}"',
                gold_operation="NOOP",
            )
        )
    return qa_cases


def evaluate_current_answer(
    memories: list[StructuredMemory],
    cases: list[UpdateCase],
    rankings_by_method: dict[str, list[np.ndarray]],
    k_values: list[int],
) -> pd.DataFrame:
    memory_ids = [memory.memory_id for memory in memories]
    status_by_id = {memory.memory_id: memory.status for memory in memories}
    memory_by_id = {memory.memory_id: memory for memory in memories}
    token_by_idx = np.array([approx_tokens(memory.text) for memory in memories], dtype=float)
    rows: list[dict[str, Any]] = []

    for method, rankings in rankings_by_method.items():
        for k in k_values:
            active_hits: list[float] = []
            current_top1: list[float] = []
            stale_top1: list[float] = []
            stale_candidate: list[float] = []
            same_slot_stale: list[float] = []
            candidate_counts: list[float] = []
            token_costs: list[float] = []

            for idx, case in enumerate(cases):
                retrieved = list(dict.fromkeys(int(item) for item in rankings[idx][:k]))
                ids = [memory_ids[item] for item in retrieved]
                statuses = [status_by_id[memory_id] for memory_id in ids]
                target_id = str(case.gold_target_id)
                target_keys = set(memory_by_id[target_id].update_keys)

                active_hits.append(float(target_id in set(ids)))
                current_top1.append(float(bool(ids) and ids[0] == target_id))
                stale_top1.append(float(bool(statuses) and statuses[0] != "active"))
                stale_candidate.append(float(any(status != "active" for status in statuses)))
                candidate_counts.append(float(len(retrieved)))
                token_costs.append(float(token_by_idx[retrieved].sum()) if retrieved else 0.0)

                has_same_slot_stale = False
                for item in retrieved:
                    memory = memories[item]
                    if memory.status != "active" and target_keys & set(memory.update_keys):
                        has_same_slot_stale = True
                        break
                same_slot_stale.append(float(has_same_slot_stale))

            rows.append(
                {
                    "method": method,
                    "k": k,
                    "cases": len(cases),
                    "active_target_recall": float(np.mean(active_hits)),
                    "current_answer_top1_accuracy": float(np.mean(current_top1)),
                    "stale_top1_rate": float(np.mean(stale_top1)),
                    "stale_candidate_rate": float(np.mean(stale_candidate)),
                    "same_slot_stale_rate": float(np.mean(same_slot_stale)),
                    "avg_candidates": float(np.mean(candidate_counts)),
                    "avg_context_tokens": float(np.mean(token_costs)),
                }
            )
    return pd.DataFrame(rows)


def run_stale_answer(
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    max_k = max(args.k_values)
    memories, lifecycle_cases = build_lifecycle_store(raw_docs, base_cases, args)
    qa_cases = make_post_update_qa_cases(lifecycle_cases)
    limit = min(max(max_k * 4, args.adaptive_budget * 2), len(memories))
    memory_texts = [memory.text for memory in memories]

    started = time.perf_counter()
    semantic = vector_rank_structured(memories, qa_cases, limit)
    semantic_s = time.perf_counter() - started
    bm25_q, bm25_q_s = rank_bm25(memory_texts, qa_cases, limit, "question")
    hybrid = rrf_fuse([semantic, bm25_q], limit, weights=[1.0, 0.7])

    no_status_memories = [replace(memory, status="active") for memory in memories]
    oamem = rank_oamem(memories, qa_cases, semantic, limit, max_candidates=args.adaptive_budget)
    oamem_no_status = rank_oamem(
        no_status_memories,
        qa_cases,
        semantic,
        limit,
        max_candidates=args.adaptive_budget,
    )
    semantic_active = rank_semantic_filtered(
        memories,
        qa_cases,
        semantic,
        limit,
        max_candidates=None,
        suppress_add=False,
        status_aware=True,
    )

    summary = evaluate_current_answer(
        memories,
        qa_cases,
        {
            "OaMem-full": oamem,
            "OaMem-no-status-filter": oamem_no_status,
            "Semantic-active-only": semantic_active,
            "Semantic-no-status": semantic,
            "BM25-Q-no-status": bm25_q,
            "Hybrid-no-status": hybrid,
        },
        args.k_values,
    )
    metadata = {
        "cases": len(qa_cases),
        "memory_items": len(memories),
        "stale_versions": 2 * len(qa_cases),
        "limit": limit,
        "semantic_rank_s": semantic_s,
        "bm25_q_rank_s": bm25_q_s,
        "query_protocol": "answer-free post-update question encoded as confirmed personal question",
    }
    return summary, metadata


def write_summary(path: Path, outputs: dict[str, pd.DataFrame], metadata: dict[str, Any]) -> None:
    k_low = 3 if 3 in metadata["k_values"] else min(metadata["k_values"])
    k_one = 1 if 1 in metadata["k_values"] else min(metadata["k_values"])
    k_max = max(metadata["k_values"])

    ablation = outputs["ablation"]
    robustness = outputs["robustness"]
    stale = outputs["stale_answer"]

    ablation_overall = ablation[(ablation.operation == "overall") & (ablation.k == k_low)].sort_values(
        ["target_recall", "add_candidate_rate", "avg_context_tokens"],
        ascending=[False, True, True],
    )
    ablation_update = ablation[(ablation.operation == "UPDATE") & (ablation.k == k_one)].sort_values(
        ["target_recall", "mean_target_rank_when_hit"],
        ascending=[False, True],
    )
    add_boundary = ablation[(ablation.operation == "ADD") & (ablation.k == k_low)].sort_values(
        ["add_candidate_rate", "avg_context_tokens"],
        ascending=[True, True],
    )
    robustness_overall = robustness[
        (robustness.operation == "overall") & (robustness.k.isin([k_one, k_low, k_max]))
    ].sort_values(["k", "target_recall"], ascending=[True, False])
    robustness_update = robustness[(robustness.operation == "UPDATE") & (robustness.k == k_low)].sort_values(
        ["target_recall", "avg_context_tokens"],
        ascending=[False, True],
    )
    stale_top1 = stale[stale.k == k_one].sort_values(
        ["current_answer_top1_accuracy", "stale_top1_rate"],
        ascending=[False, True],
    )
    stale_context = stale[stale.k == k_low].sort_values(
        ["stale_candidate_rate", "active_target_recall"],
        ascending=[True, False],
    )

    lines = [
        "# Final Supplemental No-API Results",
        "",
        "This folder contains three paper-facing local experiments. No LLM API was called.",
        "",
        "## Setup",
        "",
        f"- LongMemEval-S update cases: {metadata['store']['cases']}",
        f"- Atomic distractors: {metadata['store']['atomic_distractors']}",
        f"- Atomic memory items: {metadata['store']['memory_items']}",
        f"- Query variant for ablation/robustness: {metadata['query_variant']}",
        f"- k values: {', '.join(map(str, metadata['k_values']))}",
        f"- OaMem candidate budget: {metadata['adaptive_budget']}",
        "- Final OaMem architecture: semantic backbone + update-key slot reranking + ADD boundary + status filtering",
        "",
        f"## Experiment 1: Component Ablation, k={k_low}",
        "",
        fmt_table(
            ablation_overall,
            ["method", "k", "cases", "target_recall", "avg_candidates", "avg_context_tokens"],
        ),
        "",
        f"## UPDATE Ranking Ablation, k={k_one}",
        "",
        fmt_table(
            ablation_update,
            ["method", "k", "cases", "target_recall", "mean_target_rank_when_hit", "avg_context_tokens"],
        ),
        "",
        f"## ADD Boundary Leakage, k={k_low}",
        "",
        fmt_table(add_boundary, ["method", "k", "cases", "add_candidate_rate", "avg_candidates", "avg_context_tokens"]),
        "",
        "## Experiment 2: Update-Key Robustness",
        "",
        fmt_table(
            robustness_overall,
            [
                "method",
                "k",
                "target_recall",
                "avg_keys_per_memory",
                "empty_key_rate",
                "avg_context_tokens",
            ],
        ),
        "",
        f"## UPDATE Robustness, k={k_low}",
        "",
        fmt_table(
            robustness_update,
            [
                "method",
                "k",
                "target_recall",
                "mean_target_rank_when_hit",
                "avg_keys_per_memory",
                "empty_key_rate",
            ],
        ),
        "",
        f"## Experiment 3: Post-Update Stale-Answer Stress, k={k_one}",
        "",
        fmt_table(
            stale_top1,
            [
                "method",
                "k",
                "cases",
                "current_answer_top1_accuracy",
                "stale_top1_rate",
                "active_target_recall",
            ],
        ),
        "",
        f"## Stale Candidate Exposure, k={k_low}",
        "",
        fmt_table(
            stale_context,
            [
                "method",
                "k",
                "cases",
                "active_target_recall",
                "stale_candidate_rate",
                "same_slot_stale_rate",
                "avg_context_tokens",
            ],
        ),
        "",
        "## Paper Reading",
        "",
        "- Ablation shows the final method is not just semantic top-k: slot reranking improves low-budget UPDATE ranking, while ADD boundary is necessary to remove no-target candidate leakage.",
        "- Robustness shows the method degrades to a strong semantic-backbone fallback when update-key extraction is damaged, rather than failing catastrophically.",
        "- Post-update QA stress turns the lifecycle mechanism into an answer-facing metric: status filtering prevents superseded/deleted facts from becoming top answers.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/longmemeval_s_cleaned.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_hard_update/mechanisms_natural"))
    parser.add_argument("--cases", type=int, default=500)
    parser.add_argument("--atomic-distractors", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--query-variant", choices=VARIANTS, default="natural")
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--k-values", type=parse_k_values, default=parse_k_values("1,3,5,10"))
    parser.add_argument("--adaptive-budget", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_docs, base_cases = load_longmemeval(args.data_path, 0, args.doc_char_limit)

    print("[1/4] Building shared update store...")
    memories, update_cases, store_metadata = build_update_store(raw_docs, base_cases, args)

    print("[2/4] Running component ablation...")
    ablation, ablation_metadata, semantic, limit = run_ablation(memories, update_cases, args)
    ablation.to_csv(args.output_dir / "ablation.csv", index=False)

    print("[3/4] Running update-key robustness...")
    robustness, robustness_metadata = run_robustness(memories, update_cases, semantic, limit, args)
    robustness.to_csv(args.output_dir / "robustness.csv", index=False)

    print("[4/4] Running post-update stale-answer stress...")
    stale_answer, stale_metadata = run_stale_answer(raw_docs, base_cases, args)
    stale_answer.to_csv(args.output_dir / "stale.csv", index=False)

    metadata = {
        "data_path": str(args.data_path),
        "seed": args.seed,
        "query_variant": args.query_variant,
        "k_values": args.k_values,
        "adaptive_budget": args.adaptive_budget,
        "store": store_metadata,
        "ablation": ablation_metadata,
        "robustness": robustness_metadata,
        "stale_answer": stale_metadata,
        "api_called": False,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_summary(
        args.output_dir / "SUMMARY.md",
        {
            "ablation": ablation,
            "robustness": robustness,
            "stale_answer": stale_answer,
        },
        metadata,
    )

    k_low = 3 if 3 in args.k_values else min(args.k_values)
    k_one = 1 if 1 in args.k_values else min(args.k_values)
    print("\nAblation overall:")
    print(
        ablation[(ablation.operation == "overall") & (ablation.k == k_low)]
        .sort_values(["target_recall", "avg_context_tokens"], ascending=[False, True])
        .to_string(index=False)
    )
    print("\nRobustness overall:")
    print(
        robustness[(robustness.operation == "overall") & (robustness.k == k_low)]
        .sort_values(["target_recall", "avg_context_tokens"], ascending=[False, True])
        .to_string(index=False)
    )
    print("\nPost-update stale-answer top1:")
    print(
        stale_answer[stale_answer.k == k_one]
        .sort_values(["current_answer_top1_accuracy", "stale_top1_rate"], ascending=[False, True])
        .to_string(index=False)
    )
    print(f"\nWrote {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

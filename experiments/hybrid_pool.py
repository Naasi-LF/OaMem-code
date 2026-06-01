from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from data_core import MemoryDoc, QueryCase, UpdateCase, approx_tokens, load_longmemeval
from structured import (
    StructuredMemory,
    infer_operation,
    rank_structured_index,
    structured_query,
    vector_rank_structured,
)
from stress import (
    build_cases,
    build_distractor_pairs,
    build_lifecycle_store,
    build_oamem_store,
    evaluate_lifecycle,
    evaluate_multi_k,
)
from oamem_core import build_slot_index, rank_slot_only, slot_scores


WORD_RE = __import__("re").compile(r"[a-zA-Z][a-zA-Z0-9_+'-]{2,}")


def normalize_token(token: str) -> str:
    return token.lower().strip("'\".,:;!?()[]{}")


def lexical_tokens(text: str) -> list[str]:
    return [
        token
        for raw in WORD_RE.findall(text)
        if (token := normalize_token(raw))
        and token not in ENGLISH_STOP_WORDS
        and len(token) > 2
        and token not in {"personal", "question", "memory", "stored", "answer", "current", "confirmed"}
    ]


class BM25Index:
    def __init__(self, texts: list[str], *, k1: float = 1.2, b: float = 0.75):
        self.texts = texts
        self.k1 = k1
        self.b = b
        self.doc_lens = np.zeros(len(texts), dtype=np.float32)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.df: dict[str, int] = {}
        for doc_idx, text in enumerate(texts):
            counts = Counter(lexical_tokens(text))
            self.doc_lens[doc_idx] = sum(counts.values())
            for term, tf in counts.items():
                self.postings[term].append((doc_idx, tf))
        self.df = {term: len(items) for term, items in self.postings.items()}
        self.avgdl = float(self.doc_lens.mean()) if len(texts) else 0.0
        self.n_docs = len(texts)

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def rank(self, query: str, limit: int) -> np.ndarray:
        scores: Counter[int] = Counter()
        terms = Counter(lexical_tokens(query))
        if not terms:
            return np.array([], dtype=np.int64)
        for term, qtf in terms.items():
            idf = self.idf(term)
            for doc_idx, tf in self.postings.get(term, ()):
                dl = float(self.doc_lens[doc_idx])
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-6))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom) * (1.0 + math.log1p(qtf))
        return np.array([idx for idx, _ in scores.most_common(limit)], dtype=np.int64)


def query_text(case: UpdateCase, mode: str) -> str:
    if mode == "full":
        return case.new_memory
    if mode == "question":
        return structured_query(case.new_memory)["question"]
    raise ValueError(mode)


def rank_bm25(texts: list[str], cases: list[UpdateCase], limit: int, mode: str) -> tuple[list[np.ndarray], float]:
    started = time.perf_counter()
    index = BM25Index(texts)
    rankings = [index.rank(query_text(case, mode), limit) for case in cases]
    return rankings, time.perf_counter() - started


def rrf_fuse(
    rankings_by_source: list[list[np.ndarray]],
    limit: int,
    *,
    weights: list[float] | None = None,
    rrf_k: int = 60,
) -> list[np.ndarray]:
    weights = weights or [1.0] * len(rankings_by_source)
    fused: list[np.ndarray] = []
    for per_query in zip(*rankings_by_source):
        scores: Counter[int] = Counter()
        for source_weight, ranking in zip(weights, per_query):
            for rank, idx in enumerate(ranking, start=1):
                scores[int(idx)] += source_weight / (rrf_k + rank)
        fused.append(np.array([idx for idx, _score in scores.most_common(limit)], dtype=np.int64))
    return fused


def unique_pool(*rankings: np.ndarray) -> list[int]:
    pool: list[int] = []
    seen: set[int] = set()
    for ranking in rankings:
        for item in ranking:
            idx = int(item)
            if idx not in seen:
                seen.add(idx)
                pool.append(idx)
    return pool


def rank_hybrid_oamem(
    memories: list[StructuredMemory],
    cases: list[UpdateCase],
    semantic_rankings: list[np.ndarray],
    bm25_rankings: list[np.ndarray],
    limit: int,
    *,
    pool_l: int,
    pool_s: int,
    max_candidates: int,
    include_slot_pool: bool,
) -> list[np.ndarray]:
    slot_index = build_slot_index(memories)
    slot_rankings = rank_slot_only(memories, cases, limit) if include_slot_pool else None
    rankings: list[np.ndarray] = []
    for idx, case in enumerate(cases):
        operation = infer_operation(case.new_memory)
        if operation == "ADD":
            rankings.append(np.array([], dtype=np.int64))
            continue

        pool = unique_pool(
            semantic_rankings[idx][:pool_l],
            bm25_rankings[idx][:pool_s],
            slot_rankings[idx][:pool_s] if slot_rankings is not None else np.array([], dtype=np.int64),
        )
        pool = [item for item in pool if memories[item].status == "active"]
        current_slot_scores = slot_scores(slot_index, case)
        max_slot = max(current_slot_scores.values(), default=0.0)

        sem_rank = {int(item): rank for rank, item in enumerate(semantic_rankings[idx], start=1)}
        bm_rank = {int(item): rank for rank, item in enumerate(bm25_rankings[idx], start=1)}
        scores: Counter[int] = Counter()
        for item in pool:
            if item in sem_rank:
                scores[item] += 1.0 / sem_rank[item]
            if item in bm_rank:
                scores[item] += 0.55 / bm_rank[item]
            if max_slot > 0:
                scores[item] += 0.40 * (current_slot_scores.get(item, 0.0) / max_slot)
        keep = min(limit, max_candidates)
        rankings.append(np.array([item for item, _score in scores.most_common(keep)], dtype=np.int64))
    return rankings


def hit_flags(memory_ids: list[str], cases: list[UpdateCase], rankings: list[np.ndarray], k: int) -> list[bool | None]:
    flags: list[bool | None] = []
    for case, ranking in zip(cases, rankings):
        if case.gold_operation == "ADD":
            flags.append(None)
            continue
        retrieved = {memory_ids[int(idx)] for idx in ranking[:k]}
        flags.append(case.gold_target_id in retrieved)
    return flags


def pairwise_recovery(
    left_name: str,
    right_name: str,
    left_flags: list[bool | None],
    right_flags: list[bool | None],
    k: int,
) -> dict:
    paired = [(left, right) for left, right in zip(left_flags, right_flags) if left is not None and right is not None]
    left_only = sum(1 for left, right in paired if left and not right)
    right_only = sum(1 for left, right in paired if right and not left)
    both_hit = sum(1 for left, right in paired if left and right)
    both_miss = sum(1 for left, right in paired if not left and not right)
    total = len(paired)
    return {
        "comparison": f"{right_name} vs {left_name}",
        "k": k,
        "cases": total,
        "left_method": left_name,
        "right_method": right_name,
        "left_only": left_only,
        "right_only": right_only,
        "both_hit": both_hit,
        "both_miss": both_miss,
        "net_recovery": right_only - left_only,
        "net_recovery_rate": (right_only - left_only) / total if total else 0.0,
    }


def run_main(raw_docs: list[MemoryDoc], base_cases: list[QueryCase], args: argparse.Namespace):
    max_k = max(args.k_values)
    limit = max(max_k * 4, args.pool_l + args.pool_s, args.adaptive_budget * 2)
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
    memory_ids = [memory.memory_id for memory in memories]
    memory_texts = [memory.text for memory in memories]

    timings: dict[str, float] = {}
    started = time.perf_counter()
    semantic = vector_rank_structured(memories, remapped_cases, min(limit, len(memories)))
    timings["semantic_rank_s"] = time.perf_counter() - started
    bm25_full, timings["bm25_full_rank_s"] = rank_bm25(memory_texts, remapped_cases, min(limit, len(memories)), "full")
    bm25_question, timings["bm25_question_rank_s"] = rank_bm25(
        memory_texts,
        remapped_cases,
        min(limit, len(memories)),
        "question",
    )
    slot = rank_slot_only(memories, remapped_cases, min(limit, len(memories)))
    sem_bm25_full = rrf_fuse([semantic, bm25_full], min(limit, len(memories)), weights=[1.0, 0.7])
    sem_bm25_question = rrf_fuse([semantic, bm25_question], min(limit, len(memories)), weights=[1.0, 0.7])
    hybrid_oamem = rank_hybrid_oamem(
        memories,
        remapped_cases,
        semantic,
        bm25_question,
        min(limit, len(memories)),
        pool_l=args.pool_l,
        pool_s=args.pool_s,
        max_candidates=args.adaptive_budget,
        include_slot_pool=False,
    )
    hybrid_slot_oamem = rank_hybrid_oamem(
        memories,
        remapped_cases,
        semantic,
        bm25_question,
        min(limit, len(memories)),
        pool_l=args.pool_l,
        pool_s=args.pool_s,
        max_candidates=args.adaptive_budget,
        include_slot_pool=True,
    )

    rankings = {
        "Semantic": semantic,
        "BM25-Full": bm25_full,
        "BM25-Q": bm25_question,
        "Sem+BM25-Full": sem_bm25_full,
        "Sem+BM25-Q": sem_bm25_question,
        "Slot": slot,
        "Hybrid+OaMem": hybrid_oamem,
        "Hybrid+Slot+OaMem": hybrid_slot_oamem,
    }
    summary = evaluate_multi_k(memory_ids, memory_texts, remapped_cases, rankings, args.k_values)

    pool_k = args.pool_l + args.pool_s
    pool_rows = []
    for name, ranking in {
        "Semantic pool": semantic,
        "BM25-Full pool": bm25_full,
        "BM25-Q pool": bm25_question,
        "Sem+BM25-Q pool": sem_bm25_question,
        "Slot pool": slot,
    }.items():
        frame = evaluate_multi_k(memory_ids, memory_texts, remapped_cases, {name: ranking}, [min(pool_k, limit)])
        pool_rows.append(frame[frame.operation == "overall"])
    pool_summary = pd.concat(pool_rows, ignore_index=True)

    recovery_rows = []
    for k in args.k_values:
        semantic_flags = hit_flags(memory_ids, remapped_cases, semantic, k)
        bm25q_flags = hit_flags(memory_ids, remapped_cases, bm25_question, k)
        union_flags = hit_flags(memory_ids, remapped_cases, sem_bm25_question, k)
        hybrid_flags = hit_flags(memory_ids, remapped_cases, hybrid_oamem, k)
        hybrid_slot_flags = hit_flags(memory_ids, remapped_cases, hybrid_slot_oamem, k)
        recovery_rows.extend(
            [
                pairwise_recovery("Semantic", "BM25-Q", semantic_flags, bm25q_flags, k),
                pairwise_recovery("Semantic", "Sem+BM25-Q", semantic_flags, union_flags, k),
                pairwise_recovery("Semantic", "Hybrid+OaMem", semantic_flags, hybrid_flags, k),
                pairwise_recovery("Semantic", "Hybrid+Slot+OaMem", semantic_flags, hybrid_slot_flags, k),
            ]
        )

    metadata = {
        "cases": len(remapped_cases),
        "non_add_cases": sum(case.gold_operation != "ADD" for case in remapped_cases),
        "memory_items": len(memories),
        "atomic_distractors": len(distractors),
        "pool_l": args.pool_l,
        "pool_s": args.pool_s,
        **timings,
    }
    return summary, pool_summary, pd.DataFrame(recovery_rows), metadata


def run_lifecycle(raw_docs: list[MemoryDoc], base_cases: list[QueryCase], args: argparse.Namespace):
    max_k = max(args.k_values)
    limit = max(max_k * 4, args.pool_l + args.pool_s, args.adaptive_budget * 2)
    memories, cases = build_lifecycle_store(raw_docs, base_cases, args)
    local_limit = min(limit, len(memories))
    memory_texts = [memory.text for memory in memories]

    semantic = vector_rank_structured(memories, cases, local_limit)
    bm25_question, bm25_elapsed = rank_bm25(memory_texts, cases, local_limit, "question")
    sem_bm25_question = rrf_fuse([semantic, bm25_question], local_limit, weights=[1.0, 0.7])
    hybrid_oamem = rank_hybrid_oamem(
        memories,
        cases,
        semantic,
        bm25_question,
        local_limit,
        pool_l=args.pool_l,
        pool_s=args.pool_s,
        max_candidates=args.adaptive_budget,
        include_slot_pool=False,
    )
    summary = evaluate_lifecycle(
        memories,
        cases,
        {
            "Semantic": semantic,
            "Sem+BM25-Q": sem_bm25_question,
            "Hybrid+OaMem": hybrid_oamem,
        },
        args.k_values,
    )
    metadata = {
        "lifecycle_cases": len(cases),
        "lifecycle_memory_items": len(memories),
        "bm25_question_rank_s": bm25_elapsed,
    }
    return summary, metadata


def format_table(df: pd.DataFrame, columns: list[str]) -> str:
    local = df[columns].copy()
    for col in local.columns:
        if pd.api.types.is_float_dtype(local[col]):
            local[col] = local[col].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    return local.to_markdown(index=False)


def write_report(
    path: Path,
    summary: pd.DataFrame,
    pool_summary: pd.DataFrame,
    recovery: pd.DataFrame,
    lifecycle: pd.DataFrame,
    metadata: dict,
) -> None:
    max_k = max(metadata["k_values"])
    low_k = 3 if 3 in metadata["k_values"] else min(metadata["k_values"])
    main_low = summary[(summary.operation == "overall") & (summary.k == low_k)].sort_values(
        ["target_recall", "avg_context_tokens"], ascending=[False, True]
    )
    main_max = summary[(summary.operation == "overall") & (summary.k == max_k)].sort_values(
        ["target_recall", "avg_context_tokens"], ascending=[False, True]
    )
    update_low = summary[(summary.operation == "UPDATE") & (summary.k == low_k)].sort_values(
        ["target_recall", "avg_context_tokens"], ascending=[False, True]
    )
    add_low = summary[(summary.operation == "ADD") & (summary.k == low_k)].sort_values(
        ["add_candidate_rate", "avg_context_tokens"], ascending=[True, True]
    )
    pool_overall = pool_summary.sort_values(["target_recall", "avg_context_tokens"], ascending=[False, True])
    recovery_low = recovery[recovery.k == low_k]
    lifecycle_low = lifecycle[lifecycle.k == low_k].sort_values(
        ["stale_candidate_rate", "active_target_recall"], ascending=[True, False]
    )

    lines = [
        "# Hybrid Candidate Pool Experiment",
        "",
        "This no-API experiment tests whether BM25/inverted-index recall should expand the candidate pool before OaMem reranking.",
        "",
        "## Setup",
        "",
        f"- Cases: {metadata['main']['cases']} total, {metadata['main']['non_add_cases']} non-ADD",
        f"- Memory items: {metadata['main']['memory_items']}",
        f"- Candidate expansion: semantic top-{metadata['main']['pool_l']} plus BM25 top-{metadata['main']['pool_s']}",
        f"- k values: {', '.join(map(str, metadata['k_values']))}",
        "",
        f"## Final Retrieval, k={low_k}",
        "",
        format_table(
            main_low,
            ["method", "k", "cases", "target_recall", "avg_candidates", "avg_context_tokens", "mean_target_rank_when_hit"],
        ),
        "",
        f"## Final Retrieval, k={max_k}",
        "",
        format_table(
            main_max,
            ["method", "k", "cases", "target_recall", "avg_candidates", "avg_context_tokens", "mean_target_rank_when_hit"],
        ),
        "",
        f"## UPDATE Slice, k={low_k}",
        "",
        format_table(update_low, ["method", "k", "cases", "target_recall", "avg_context_tokens", "mean_target_rank_when_hit"]),
        "",
        f"## ADD Candidate Leakage, k={low_k}",
        "",
        format_table(add_low, ["method", "k", "cases", "add_candidate_rate", "avg_candidates", "avg_context_tokens"]),
        "",
        "## Expanded Pool Recall",
        "",
        format_table(pool_overall, ["method", "k", "cases", "target_recall", "avg_candidates", "avg_context_tokens"]),
        "",
        f"## Pairwise Recovery vs Semantic, k={low_k}",
        "",
        format_table(recovery_low, ["comparison", "k", "cases", "left_only", "right_only", "net_recovery", "net_recovery_rate"]),
        "",
        f"## Lifecycle, k={low_k}",
        "",
        format_table(
            lifecycle_low,
            ["method", "k", "cases", "active_target_recall", "stale_candidate_rate", "same_slot_stale_rate", "avg_context_tokens"],
        ),
        "",
        "## Timing",
        "",
        f"- Semantic ranking: {metadata['main']['semantic_rank_s']:.3f}s",
        f"- BM25 full ranking: {metadata['main']['bm25_full_rank_s']:.3f}s",
        f"- BM25 question ranking: {metadata['main']['bm25_question_rank_s']:.3f}s",
        "",
        "## Reading",
        "",
        "- BM25-Q uses the extracted personal question as the lexical query, avoiding UPDATE drift from the new answer value.",
        "- BM25-Full uses the whole update text and can be noisier because UPDATE contains the new answer.",
        "- Hybrid+OaMem expands the pool with BM25-Q, then applies ADD suppression, status filtering, and slot-aware reranking.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_k_values(raw: str) -> list[int]:
    values = sorted({int(item.strip()) for item in raw.split(",") if item.strip()})
    if not values:
        raise ValueError("At least one k value is required.")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/longmemeval_s_cleaned.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/scratch/hybrid_pool"))
    parser.add_argument("--cases", type=int, default=500)
    parser.add_argument("--atomic-distractors", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--k-values", type=parse_k_values, default=parse_k_values("1,3,5,10"))
    parser.add_argument("--pool-l", type=int, default=20)
    parser.add_argument("--pool-s", type=int, default=20)
    parser.add_argument("--adaptive-budget", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_docs, base_cases = load_longmemeval(args.data_path, 0, args.doc_char_limit)

    summary, pool_summary, recovery, main_metadata = run_main(raw_docs, base_cases, args)
    lifecycle, lifecycle_metadata = run_lifecycle(raw_docs, base_cases, args)
    metadata = {
        "main": main_metadata,
        "lifecycle": lifecycle_metadata,
        "k_values": args.k_values,
        "adaptive_budget": args.adaptive_budget,
        "seed": args.seed,
        "data_path": str(args.data_path),
    }
    summary.to_csv(args.output_dir / "hybrid.csv", index=False)
    pool_summary.to_csv(args.output_dir / "pool.csv", index=False)
    recovery.to_csv(args.output_dir / "recovery.csv", index=False)
    lifecycle.to_csv(args.output_dir / "lifecycle.csv", index=False)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(args.output_dir / "report.md", summary, pool_summary, recovery, lifecycle, metadata)

    low_k = 3 if 3 in args.k_values else min(args.k_values)
    print(f"# Final k={low_k}")
    print(
        summary[(summary.operation == "overall") & (summary.k == low_k)]
        .sort_values(["target_recall", "avg_context_tokens"], ascending=[False, True])
        .to_string(index=False)
    )
    print(f"\n# UPDATE k={low_k}")
    print(
        summary[(summary.operation == "UPDATE") & (summary.k == low_k)]
        .sort_values(["target_recall", "avg_context_tokens"], ascending=[False, True])
        .to_string(index=False)
    )
    print(f"\n# Pairwise recovery k={low_k}")
    print(recovery[recovery.k == low_k].to_string(index=False))
    print(f"\nWrote {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data_core import (
    MemoryDoc,
    QueryCase,
    UpdateCase,
    approx_tokens,
    load_longmemeval,
    make_retrieval_rankings,
    new_memory_for_operation,
    select_balanced_cases,
)
from baselines import (
    StyleMemory,
    make_style_memory,
    rank_semantic,
    rank_style_memories,
)
from structured import (
    StructuredMemory,
    rank_structured_adaptive,
    rank_structured_index,
    structured_memory,
    vector_rank_structured,
)
from mem0_like import Mem0StyleMemory, extract_entities, infer_categories
from lifecycle import active_only_vector_rankings
from update_cases import (
    answer_type,
    build_answer_buckets,
    build_type_consistent_cases,
    build_type_consistent_raw_store,
    choose_same_type_answer,
    unique_merge,
)


WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+'-]{2,}")
ROLE_RE = re.compile(r"^(user|assistant|system)\s*:\s*", re.IGNORECASE)


@dataclass(frozen=True)
class FactPair:
    pair_id: str
    question: str
    answer: str


def clean_text(text: str, max_chars: int = 220) -> str:
    compact = " ".join(text.replace("\n", " ").split())
    return compact[:max_chars].strip()


def content_tokens(text: str, limit: int = 6) -> list[str]:
    stop = {
        "about",
        "after",
        "again",
        "assistant",
        "before",
        "could",
        "would",
        "there",
        "their",
        "this",
        "that",
        "with",
        "from",
        "have",
        "your",
        "user",
        "please",
    }
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in WORD_RE.findall(text):
        token = raw.lower().strip("'\".,:;!?()[]{}")
        if len(token) < 4 or token in stop or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
        if len(tokens) >= limit:
            break
    return tokens


def raw_doc_to_pair(doc: MemoryDoc, ordinal: int) -> FactPair | None:
    lines = [line.strip() for line in doc.text.splitlines() if line.strip()]
    if not lines:
        return None
    user_lines = [ROLE_RE.sub("", line).strip() for line in lines if line.lower().startswith("user:")]
    seed = user_lines[0] if user_lines else ROLE_RE.sub("", lines[0]).strip()
    seed = clean_text(seed, 220)
    if len(seed) < 24:
        return None
    topic_terms = content_tokens(seed, 5)
    topic = " ".join(topic_terms) if topic_terms else f"archive note {ordinal}"
    question = f"What personal detail is stored about {topic} in archive note {ordinal}?"
    return FactPair(pair_id=f"raw_{doc.doc_id}_{ordinal}", question=question, answer=seed)


def build_distractor_pairs(
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    selected_source_ids: set[str],
    count: int,
    seed: int,
) -> list[FactPair]:
    rng = random.Random(seed)
    selected_relevant_doc_ids: set[str] = set()
    for case in base_cases:
        if case.query_id in selected_source_ids:
            selected_relevant_doc_ids.update(case.relevant_doc_ids)

    candidates = [doc for doc in raw_docs if doc.doc_id not in selected_relevant_doc_ids]
    rng.shuffle(candidates)

    pairs: list[FactPair] = []
    for ordinal, doc in enumerate(candidates):
        pair = raw_doc_to_pair(doc, ordinal)
        if pair is not None:
            pairs.append(pair)
        if len(pairs) >= count:
            break

    if len(pairs) >= count:
        return pairs

    # Fallback: LongMemEval-S only has 500 labeled questions, so if raw snippets
    # are exhausted we recycle QA pairs with unique archive ids.
    qa_pool = [case for case in base_cases if case.answer and case.query_id not in selected_source_ids]
    if not qa_pool:
        qa_pool = [case for case in base_cases if case.answer]
    while len(pairs) < count and qa_pool:
        case = rng.choice(qa_pool)
        suffix = len(pairs)
        pairs.append(
            FactPair(
                pair_id=f"qa_repeat_{case.query_id}_{suffix}",
                question=f"{case.question} Archive variant {suffix}.",
                answer=case.answer,
            )
        )
    return pairs


def make_mem0_memory(memory_id: str, question: str, answer: str) -> Mem0StyleMemory:
    memory = (
        "User memory.\n"
        f"Personal question: \"{question}\"\n"
        f"Stored answer: \"{answer}\"\n"
        f"Categories: {', '.join(infer_categories(question, answer))}"
    )
    return Mem0StyleMemory(
        memory_id=memory_id,
        memory=memory,
        categories=infer_categories(question, answer),
        entities=extract_entities(f"{question} {answer}"),
    )


def build_cases(base_cases: list[QueryCase], total_cases: int, seed: int) -> list[UpdateCase]:
    return build_type_consistent_cases(base_cases, total_cases, seed)


def build_mem0_store(
    cases: list[UpdateCase],
    base_by_id: dict[str, QueryCase],
    distractors: list[FactPair],
    seed: int,
) -> tuple[list[Mem0StyleMemory], list[UpdateCase]]:
    rng = random.Random(seed)
    memories: list[Mem0StyleMemory] = []
    remapped: list[UpdateCase] = []
    for case in cases:
        target_id = None
        target_text = None
        if case.gold_operation != "ADD":
            source = base_by_id[case.source_query_id]
            target_id = f"mem0_{case.case_id}"
            memory = make_mem0_memory(target_id, source.question, source.answer)
            memories.append(memory)
            target_text = memory.memory
        remapped.append(replace(case, gold_target_id=target_id, gold_target_text=target_text))
    for pair in distractors:
        memories.append(make_mem0_memory(f"mem0_d_{pair.pair_id}", pair.question, pair.answer))
    rng.shuffle(memories)
    return memories, remapped


def build_style_store(
    style: str,
    cases: list[UpdateCase],
    base_by_id: dict[str, QueryCase],
    distractors: list[FactPair],
    seed: int,
) -> tuple[list[StyleMemory], list[UpdateCase]]:
    rng = random.Random(seed)
    memories: list[StyleMemory] = []
    remapped: list[UpdateCase] = []
    ordinal = 0
    for case in cases:
        target_id = None
        target_text = None
        if case.gold_operation != "ADD":
            source = base_by_id[case.source_query_id]
            target_id = f"{style}_{case.case_id}"
            memory = make_style_memory(style, target_id, source.question, source.answer, ordinal)
            memories.append(memory)
            target_text = memory.text
            ordinal += 1
        remapped.append(replace(case, gold_target_id=target_id, gold_target_text=target_text))
    for pair in distractors:
        memories.append(make_style_memory(style, f"{style}_d_{pair.pair_id}", pair.question, pair.answer, ordinal))
        ordinal += 1
    rng.shuffle(memories)
    return memories, remapped


def build_oamem_store(
    cases: list[UpdateCase],
    base_by_id: dict[str, QueryCase],
    distractors: list[FactPair],
    seed: int,
) -> tuple[list[StructuredMemory], list[UpdateCase]]:
    rng = random.Random(seed)
    memories: list[StructuredMemory] = []
    remapped: list[UpdateCase] = []
    for case in cases:
        target_id = None
        target_text = None
        if case.gold_operation != "ADD":
            source = base_by_id[case.source_query_id]
            target_id = f"oamem_{case.case_id}"
            memory = structured_memory(target_id, source.question, source.answer)
            memories.append(memory)
            target_text = memory.text
        remapped.append(replace(case, gold_target_id=target_id, gold_target_text=target_text))
    for pair in distractors:
        memories.append(structured_memory(f"oamem_d_{pair.pair_id}", pair.question, pair.answer))
    rng.shuffle(memories)
    return memories, remapped


def evaluate_multi_k(
    memory_ids: list[str],
    memory_texts: list[str],
    update_cases: list[UpdateCase],
    rankings_by_method: dict[str, list[np.ndarray]],
    k_values: list[int],
) -> pd.DataFrame:
    token_by_idx = np.array([approx_tokens(text) for text in memory_texts], dtype=float)
    rows: list[dict] = []
    for method, rankings in rankings_by_method.items():
        for k in k_values:
            for operation in ["overall", "ADD", "UPDATE", "DELETE", "NOOP"]:
                selected = [
                    i
                    for i, case in enumerate(update_cases)
                    if (case.gold_operation != "ADD" if operation == "overall" else case.gold_operation == operation)
                ]
                hits: list[float] = []
                add_candidates: list[float] = []
                candidate_counts: list[float] = []
                token_costs: list[float] = []
                ranks: list[int] = []
                for idx in selected:
                    case = update_cases[idx]
                    retrieved = list(dict.fromkeys(int(item) for item in rankings[idx][:k]))
                    retrieved_ids = [memory_ids[item] for item in retrieved]
                    candidate_counts.append(float(len(retrieved)))
                    token_costs.append(float(token_by_idx[retrieved].sum()) if retrieved else 0.0)
                    if case.gold_operation == "ADD":
                        add_candidates.append(float(bool(retrieved)))
                    else:
                        hit = case.gold_target_id in set(retrieved_ids)
                        hits.append(float(hit))
                        rank = 0
                        for position, memory_id in enumerate(retrieved_ids, start=1):
                            if memory_id == case.gold_target_id:
                                rank = position
                                break
                        ranks.append(rank)
                rows.append(
                    {
                        "method": method,
                        "k": k,
                        "operation": operation,
                        "cases": len(selected),
                        "target_recall": float(np.mean(hits)) if hits else np.nan,
                        "add_candidate_rate": float(np.mean(add_candidates)) if add_candidates else np.nan,
                        "avg_candidates": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
                        "avg_context_tokens": float(np.mean(token_costs)) if token_costs else 0.0,
                        "mean_target_rank_when_hit": float(np.mean([rank for rank in ranks if rank > 0]))
                        if any(rank > 0 for rank in ranks)
                        else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def make_raw_args(args: argparse.Namespace, max_k: int) -> SimpleNamespace:
    return SimpleNamespace(
        k=max_k,
        tfidf_max_features=args.tfidf_max_features,
        keywords_per_doc=args.keywords_per_doc,
        query_terms=args.query_terms,
        keyword_weight=args.keyword_weight,
        tag_weight=args.tag_weight,
    )


def run_main_retrieval(
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    max_k = max(args.k_values)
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
    limit = max(max_k * 4, args.adaptive_budget * 2)

    frames: list[pd.DataFrame] = []

    raw_docs_store, raw_cases = build_type_consistent_raw_store(
        raw_docs,
        base_cases,
        args.cases,
        args.raw_distractors,
        args.seed,
    )
    raw_rankings = make_retrieval_rankings(raw_docs_store, raw_cases, make_raw_args(args, max_k))["Index+Vector/Union"]
    frames.append(
        evaluate_multi_k(
            [doc.doc_id for doc in raw_docs_store],
            [doc.text for doc in raw_docs_store],
            raw_cases,
            {"Raw RAG": raw_rankings},
            args.k_values,
        )
    )

    mem0_memories, mem0_cases = build_mem0_store(cases, base_by_id, distractors, args.seed)
    mem0_rankings = rank_semantic(
        [memory.memory for memory in mem0_memories],
        [case.new_memory for case in mem0_cases],
        min(limit, len(mem0_memories)),
    )
    frames.append(
        evaluate_multi_k(
            [memory.memory_id for memory in mem0_memories],
            [memory.memory for memory in mem0_memories],
            mem0_cases,
            {"Mem0": mem0_rankings},
            args.k_values,
        )
    )

    for style, name in [("memgpt", "MemGPT"), ("zep", "Zep"), ("langmem", "LangMem")]:
        style_memories, style_cases = build_style_store(style, cases, base_by_id, distractors, args.seed)
        style_rankings = rank_style_memories(style, style_memories, style_cases, min(limit, len(style_memories)))
        frames.append(
            evaluate_multi_k(
                [memory.memory_id for memory in style_memories],
                [memory.text for memory in style_memories],
                style_cases,
                {name: style_rankings},
                args.k_values,
            )
        )

    oamem_memories, oamem_cases = build_oamem_store(cases, base_by_id, distractors, args.seed)
    local_limit = min(limit, len(oamem_memories))
    vector_rankings = vector_rank_structured(oamem_memories, oamem_cases, local_limit)
    index_rankings = rank_structured_index(oamem_memories, oamem_cases, local_limit)
    adaptive_rankings = rank_structured_adaptive(vector_rankings, index_rankings, oamem_cases, args.adaptive_budget)
    frames.append(
        evaluate_multi_k(
            [memory.memory_id for memory in oamem_memories],
            [memory.text for memory in oamem_memories],
            oamem_cases,
            {"OaMem": adaptive_rankings},
            args.k_values,
        )
    )

    no_slot_memories = [replace(memory, update_keys=()) for memory in oamem_memories]
    no_slot_index = rank_structured_index(no_slot_memories, oamem_cases, local_limit)
    no_slot_adaptive = rank_structured_adaptive(vector_rankings, no_slot_index, oamem_cases, args.adaptive_budget)
    ablation = evaluate_multi_k(
        [memory.memory_id for memory in oamem_memories],
        [memory.text for memory in oamem_memories],
        oamem_cases,
        {
            "OaMem": adaptive_rankings,
            "No Slot": no_slot_adaptive,
            "Vector": vector_rankings,
            "Index": index_rankings,
            "Union": [unique_merge(index, vector) for index, vector in zip(index_rankings, vector_rankings)],
        },
        args.k_values,
    )

    metadata = {
        "cases": len(cases),
        "non_add_cases": sum(case.gold_operation != "ADD" for case in cases),
        "raw_memory_items": len(raw_docs_store),
        "atomic_memory_items": len(oamem_memories),
        "raw_distractors": args.raw_distractors,
        "atomic_distractors": len(distractors),
    }
    return pd.concat(frames, ignore_index=True), ablation, metadata


def build_lifecycle_store(
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    args: argparse.Namespace,
) -> tuple[list[StructuredMemory], list[UpdateCase]]:
    rng = random.Random(args.seed + 31)
    buckets = build_answer_buckets(base_cases)
    selectable = [
        case
        for case in base_cases
        if case.answer and answer_type(case.question, case.answer) in buckets
    ]
    selected = select_balanced_cases(selectable, args.cases, args.seed + 31)
    selected_source_ids = {case.query_id for case in selected}
    distractors = build_distractor_pairs(
        raw_docs,
        base_cases,
        selected_source_ids,
        args.atomic_distractors,
        args.seed + 37,
    )

    memories: list[StructuredMemory] = []
    update_cases: list[UpdateCase] = []
    for i, case in enumerate(selected):
        old_answer = choose_same_type_answer(case, buckets, rng)
        deleted_answer = choose_same_type_answer(case, buckets, rng)
        active_id = f"life_{i:04d}_active"
        old_id = f"life_{i:04d}_superseded"
        deleted_id = f"life_{i:04d}_deleted"
        active = structured_memory(active_id, case.question, case.answer, status="active")
        memories.append(active)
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
                gold_target_text=active.text,
                question=case.question,
                gold_answer=case.answer,
            )
        )

    for pair in distractors:
        memories.append(structured_memory(f"life_d_{pair.pair_id}", pair.question, pair.answer, status="active"))
    rng.shuffle(memories)
    return memories, update_cases


def evaluate_lifecycle(
    memories: list[StructuredMemory],
    update_cases: list[UpdateCase],
    rankings_by_method: dict[str, list[np.ndarray]],
    k_values: list[int],
) -> pd.DataFrame:
    memory_ids = [memory.memory_id for memory in memories]
    status_by_id = {memory.memory_id: memory.status for memory in memories}
    token_by_idx = np.array([approx_tokens(memory.text) for memory in memories], dtype=float)
    target_keys = {
        case.gold_target_id: set(next(memory.update_keys for memory in memories if memory.memory_id == case.gold_target_id))
        for case in update_cases
    }
    rows: list[dict] = []
    for method, rankings in rankings_by_method.items():
        for k in k_values:
            target_hits: list[float] = []
            stale_candidate: list[float] = []
            stale_top1: list[float] = []
            same_slot_stale: list[float] = []
            candidate_counts: list[float] = []
            token_costs: list[float] = []
            for idx, case in enumerate(update_cases):
                retrieved = list(dict.fromkeys(int(item) for item in rankings[idx][:k]))
                ids = [memory_ids[item] for item in retrieved]
                statuses = [status_by_id[memory_id] for memory_id in ids]
                target_hits.append(float(case.gold_target_id in set(ids)))
                stale_candidate.append(float(any(status != "active" for status in statuses)))
                stale_top1.append(float(bool(statuses) and statuses[0] != "active"))
                candidate_counts.append(float(len(retrieved)))
                token_costs.append(float(token_by_idx[retrieved].sum()) if retrieved else 0.0)
                key_set = target_keys[case.gold_target_id]
                stale_same_slot = False
                for item in retrieved:
                    memory = memories[item]
                    if memory.status != "active" and key_set & set(memory.update_keys):
                        stale_same_slot = True
                        break
                same_slot_stale.append(float(stale_same_slot))
            rows.append(
                {
                    "method": method,
                    "k": k,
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


def run_lifecycle(
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict]:
    max_k = max(args.k_values)
    memories, cases = build_lifecycle_store(raw_docs, base_cases, args)
    limit = min(max(max_k * 4, args.adaptive_budget * 2), len(memories))

    status_index = rank_structured_index(memories, cases, limit)
    status_vector = active_only_vector_rankings(memories, cases, limit)
    status_adaptive = rank_structured_adaptive(status_vector, status_index, cases, args.adaptive_budget)

    no_status_memories = [replace(memory, status="active") for memory in memories]
    no_status_index = rank_structured_index(no_status_memories, cases, limit)
    no_status_vector = vector_rank_structured(no_status_memories, cases, limit)
    no_status_adaptive = rank_structured_adaptive(no_status_vector, no_status_index, cases, args.adaptive_budget)

    summary = evaluate_lifecycle(
        memories,
        cases,
        {
            "OaMem": status_adaptive,
            "Vector": status_vector,
            "Index": status_index,
            "No Status": no_status_adaptive,
            "No Status Vector": no_status_vector,
        },
        args.k_values,
    )
    metadata = {
        "lifecycle_cases": len(cases),
        "lifecycle_memory_items": len(memories),
        "stale_versions": 2 * len(cases),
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
    main: pd.DataFrame,
    ablation: pd.DataFrame,
    lifecycle: pd.DataFrame,
    metadata: dict,
) -> None:
    max_k = int(max(main.k))
    main_k10 = main[(main.operation == "overall") & (main.k == max_k)].sort_values(
        ["target_recall", "avg_context_tokens"], ascending=[False, True]
    )
    main_k3 = main[(main.operation == "overall") & (main.k == 3)].sort_values(
        ["target_recall", "avg_context_tokens"], ascending=[False, True]
    )
    ablation_k3 = ablation[(ablation.operation == "overall") & (ablation.k == 3)].sort_values(
        ["target_recall", "avg_context_tokens"], ascending=[False, True]
    )
    lifecycle_k3 = lifecycle[lifecycle.k == 3].sort_values(
        ["stale_candidate_rate", "active_target_recall"], ascending=[True, False]
    )
    lines = [
        "# No-API Stress Suite",
        "",
        "This run expands the local benchmark to the full LongMemEval-S question set and larger memory pools without calling any LLM API.",
        "",
        "## Setup",
        "",
        f"- Cases: {metadata['main']['cases']} total, {metadata['main']['non_add_cases']} non-ADD target cases",
        f"- Raw RAG memory items: {metadata['main']['raw_memory_items']}",
        f"- Atomic memory items: {metadata['main']['atomic_memory_items']}",
        f"- Lifecycle memory items: {metadata['lifecycle']['lifecycle_memory_items']}",
        f"- k values: {', '.join(map(str, metadata['k_values']))}",
        f"- Adaptive budget: {metadata['adaptive_budget']}",
        "",
        f"## Main Retrieval, k={max_k}",
        "",
        format_table(
            main_k10,
            [
                "method",
                "k",
                "cases",
                "target_recall",
                "avg_candidates",
                "avg_context_tokens",
                "mean_target_rank_when_hit",
            ],
        ),
        "",
        "## Low-k Retrieval, k=3",
        "",
        format_table(
            main_k3,
            [
                "method",
                "k",
                "cases",
                "target_recall",
                "avg_candidates",
                "avg_context_tokens",
                "mean_target_rank_when_hit",
            ],
        ),
        "",
        "## OaMem Ablation, k=3",
        "",
        format_table(
            ablation_k3,
            [
                "method",
                "k",
                "cases",
                "target_recall",
                "avg_candidates",
                "avg_context_tokens",
                "mean_target_rank_when_hit",
            ],
        ),
        "",
        "## Lifecycle Stress, k=3",
        "",
        format_table(
            lifecycle_k3,
            [
                "method",
                "k",
                "cases",
                "active_target_recall",
                "stale_candidate_rate",
                "stale_top1_rate",
                "same_slot_stale_rate",
                "avg_context_tokens",
            ],
        ),
        "",
        "## Reading",
        "",
        "- Main retrieval tests whether the right target memory can be found under a larger memory pool.",
        "- The ablation table checks whether slot/update-key retrieval is actually carrying OaMem.",
        "- Lifecycle stress intentionally creates active, superseded, and deleted versions of the same fact slot, so stale leakage is the key metric.",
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
    parser.add_argument("--output-dir", type=Path, default=Path("results/scratch/stress"))
    parser.add_argument("--cases", type=int, default=500)
    parser.add_argument("--raw-distractors", type=int, default=10_000)
    parser.add_argument("--atomic-distractors", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--k-values", type=parse_k_values, default=parse_k_values("1,3,5,10"))
    parser.add_argument("--adaptive-budget", type=int, default=8)
    parser.add_argument("--tfidf-max-features", type=int, default=80_000)
    parser.add_argument("--keywords-per-doc", type=int, default=35)
    parser.add_argument("--query-terms", type=int, default=16)
    parser.add_argument("--keyword-weight", type=float, default=1.0)
    parser.add_argument("--tag-weight", type=float, default=0.18)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_docs, base_cases = load_longmemeval(args.data_path, 0, args.doc_char_limit)

    main_summary, ablation_summary, main_metadata = run_main_retrieval(raw_docs, base_cases, args)
    lifecycle_summary, lifecycle_metadata = run_lifecycle(raw_docs, base_cases, args)
    metadata = {
        "main": main_metadata,
        "lifecycle": lifecycle_metadata,
        "k_values": args.k_values,
        "adaptive_budget": args.adaptive_budget,
        "data_path": str(args.data_path),
        "seed": args.seed,
    }

    main_summary.to_csv(args.output_dir / "main_retrieval_summary.csv", index=False)
    ablation_summary.to_csv(args.output_dir / "oamem_ablation_summary.csv", index=False)
    lifecycle_summary.to_csv(args.output_dir / "lifecycle_summary.csv", index=False)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(args.output_dir / "no_api_stress_report.md", main_summary, ablation_summary, lifecycle_summary, metadata)

    max_k = max(args.k_values)
    print(f"# Main k={max_k}")
    print(
        main_summary[(main_summary.operation == "overall") & (main_summary.k == max_k)]
        .sort_values(["target_recall", "avg_context_tokens"], ascending=[False, True])
        .to_string(index=False)
    )
    print("\n# Ablation k=3")
    print(
        ablation_summary[(ablation_summary.operation == "overall") & (ablation_summary.k == 3)]
        .sort_values(["target_recall", "avg_context_tokens"], ascending=[False, True])
        .to_string(index=False)
    )
    print("\n# Lifecycle k=3")
    print(
        lifecycle_summary[lifecycle_summary.k == 3]
        .sort_values(["stale_candidate_rate", "active_target_recall"], ascending=[True, False])
        .to_string(index=False)
    )
    print(f"\nWrote {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from baselines import rank_semantic, rank_style_memories
from data_core import MemoryDoc, QueryCase, UpdateCase, load_longmemeval, make_retrieval_rankings
from oamem_core import rank_oamem
from stress import (
    FactPair,
    build_cases,
    build_distractor_pairs,
    build_mem0_store,
    build_oamem_store,
    build_style_store,
    evaluate_multi_k,
    make_raw_args,
)
from structured import tokenize, vector_rank_structured
from update_cases import answer_type, build_type_consistent_raw_store


METHOD_KINDS = ("Raw RAG", "Mem0", "MemGPT", "Zep", "LangMem", "OaMem")
VARIANTS = ("exact_question", "cue5", "cue2", "natural", "answer_only")


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_int_csv(raw: str) -> list[int]:
    values = sorted({int(item.strip()) for item in raw.split(",") if item.strip()})
    if not values:
        raise ValueError("At least one integer value is required.")
    return values


def top_cue(question: str, n: int) -> str:
    tokens: list[str] = []
    seen: set[str] = set()
    for token in tokenize(question):
        if len(token) <= 3 or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
        if len(tokens) >= n:
            break
    return " ".join(tokens) or question


def natural_slot(question: str) -> str:
    lowered = question.lower()
    if any(term in lowered for term in ["degree", "school", "university", "course", "class"]):
        prefix = "education detail"
    elif any(term in lowered for term in ["where", "city", "country", "address", "location", "live"]):
        prefix = "location detail"
    elif any(term in lowered for term in ["prefer", "favorite", "like", "recommend", "enjoy"]):
        prefix = "preference"
    elif any(term in lowered for term in ["when", "date", "time", "first", "last", "before", "after"]):
        prefix = "timeline detail"
    elif any(term in lowered for term in ["who", "name", "friend", "mother", "father", "wife", "husband"]):
        prefix = "relationship detail"
    elif any(term in lowered for term in ["how many", "count", "number", "total"]):
        prefix = "quantity detail"
    else:
        prefix = "personal detail"
    cue = top_cue(question, 3)
    return f"{prefix}: {cue}"


def variant_new_memory(case: UpdateCase, variant: str) -> str:
    if variant == "exact_question":
        return case.new_memory
    if variant == "cue5":
        slot = top_cue(case.question, 5)
    elif variant == "cue2":
        slot = top_cue(case.question, 2)
    elif variant == "natural":
        slot = natural_slot(case.question)
    elif variant == "answer_only":
        slot = ""
    else:
        raise ValueError(f"Unknown query variant: {variant}")

    slot_text = f" Topic cue: {slot}." if slot else ""
    if case.gold_operation == "ADD":
        return (
            "New user memory. No previous memory is expected for this fact."
            f"{slot_text} Current answer: \"{case.gold_answer}\"."
        )
    if case.gold_operation == "UPDATE":
        return (
            "The user provided an updated/corrected fact."
            f"{slot_text} Current answer should now be: \"{case.gold_answer}\"."
        )
    if case.gold_operation == "DELETE":
        return f"The user asked to forget or remove an existing memory.{slot_text}"
    if case.gold_operation == "NOOP":
        return (
            "The user confirmed an already stored fact."
            f"{slot_text} Confirmed answer: \"{case.gold_answer}\"."
        )
    raise ValueError(case.gold_operation)


def apply_query_variant(cases: list[UpdateCase], variant: str) -> list[UpdateCase]:
    return [replace(case, new_memory=variant_new_memory(case, variant)) for case in cases]


def overlap_score(left: str, right: str) -> int:
    return len(set(tokenize(left)) & set(tokenize(right)))


def build_hard_negative_pairs(
    base_cases: list[QueryCase],
    update_cases: list[UpdateCase],
    selected_source_ids: set[str],
    per_case: int,
    seed: int,
) -> list[FactPair]:
    if per_case <= 0:
        return []

    rng = random.Random(seed)
    base_by_id = {case.query_id: case for case in base_cases}
    candidates = [case for case in base_cases if case.answer and case.query_id not in selected_source_ids]
    by_answer_type: dict[str, list[QueryCase]] = defaultdict(list)
    by_question_type: dict[str, list[QueryCase]] = defaultdict(list)
    for case in candidates:
        by_answer_type[answer_type(case.question, case.answer)].append(case)
        by_question_type[case.question_type].append(case)

    pairs: list[FactPair] = []
    seen: set[str] = set()
    for update in update_cases:
        source = base_by_id.get(update.source_query_id)
        if source is None:
            continue

        pools: list[QueryCase] = []
        pools.extend(by_answer_type.get(answer_type(source.question, update.gold_answer), []))
        pools.extend(by_question_type.get(source.question_type, []))
        if not pools:
            pools = candidates

        deduped = {case.query_id: case for case in pools if case.query_id != source.query_id}
        ranked = sorted(
            deduped.values(),
            key=lambda case: (
                overlap_score(source.question, case.question),
                case.question_type == source.question_type,
                answer_type(case.question, case.answer) == answer_type(source.question, update.gold_answer),
            ),
            reverse=True,
        )
        top_pool = ranked[: max(20, per_case * 8)]
        rng.shuffle(top_pool)

        chosen = top_pool[:per_case]
        for offset, other in enumerate(chosen):
            pair_id = f"hard_{update.case_id}_{other.query_id}_{offset}"
            if pair_id in seen:
                continue
            seen.add(pair_id)
            # Alternate between normal hard negatives and same-answer wrong-slot negatives.
            answer = update.gold_answer if offset % 2 else other.answer
            question = other.question
            if offset % 2:
                question = f"{other.question} Related value from another user fact."
            pairs.append(FactPair(pair_id=pair_id, question=question, answer=answer))
    return pairs


def build_atomic_distractors(
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    update_cases: list[UpdateCase],
    selected_source_ids: set[str],
    args: argparse.Namespace,
    seed: int,
) -> tuple[list[FactPair], dict[str, int]]:
    hard = build_hard_negative_pairs(
        base_cases,
        update_cases,
        selected_source_ids,
        args.hard_negatives_per_case,
        seed + 101,
    )
    hard = hard[: args.atomic_distractors]
    filler_needed = max(0, args.atomic_distractors - len(hard))
    filler = build_distractor_pairs(raw_docs, base_cases, selected_source_ids, filler_needed, seed + 19)
    distractors = hard + filler
    rng = random.Random(seed + 303)
    rng.shuffle(distractors)
    return distractors, {
        "hard_negatives": len(hard),
        "filler_distractors": len(filler),
        "total_atomic_distractors": len(distractors),
    }


def timed_rank(name: str, seed: int, variant: str, cases: int, fn):
    started = time.perf_counter()
    rankings = fn()
    elapsed = time.perf_counter() - started
    return rankings, {
        "seed": seed,
        "query_variant": variant,
        "method": name,
        "rank_total_s": elapsed,
        "rank_ms_per_case": 1000.0 * elapsed / max(cases, 1),
    }


def evaluate_method(
    method: str,
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    exact_cases: list[UpdateCase],
    variant: str,
    distractors: list[FactPair],
    seed: int,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    max_k = max(args.k_values)
    limit = max(max_k * 4, args.adaptive_budget * 2)

    if method == "Raw RAG":
        raw_store, raw_cases = build_type_consistent_raw_store(
            raw_docs,
            base_cases,
            args.cases,
            args.raw_distractors,
            seed,
        )
        variant_cases = apply_query_variant(raw_cases, variant)
        rankings, timing = timed_rank(
            method,
            seed,
            variant,
            len(variant_cases),
            lambda: make_retrieval_rankings(raw_store, variant_cases, make_raw_args(args, max_k))["Vector-only/TFIDF"],
        )
        frame = evaluate_multi_k(
            [doc.doc_id for doc in raw_store],
            [doc.text for doc in raw_store],
            variant_cases,
            {method: rankings},
            args.k_values,
        )
        return frame, timing

    base_by_id = {case.query_id: case for case in base_cases}
    if method == "Mem0":
        memories, remapped = build_mem0_store(exact_cases, base_by_id, distractors, seed)
        variant_cases = apply_query_variant(remapped, variant)
        rankings, timing = timed_rank(
            method,
            seed,
            variant,
            len(variant_cases),
            lambda: rank_semantic(
                [memory.memory for memory in memories],
                [case.new_memory for case in variant_cases],
                min(limit, len(memories)),
            ),
        )
        frame = evaluate_multi_k(
            [memory.memory_id for memory in memories],
            [memory.memory for memory in memories],
            variant_cases,
            {method: rankings},
            args.k_values,
        )
        return frame, timing

    if method in {"MemGPT", "Zep", "LangMem"}:
        style = {"MemGPT": "memgpt", "Zep": "zep", "LangMem": "langmem"}[method]
        memories, remapped = build_style_store(style, exact_cases, base_by_id, distractors, seed)
        variant_cases = apply_query_variant(remapped, variant)
        rankings, timing = timed_rank(
            method,
            seed,
            variant,
            len(variant_cases),
            lambda: rank_style_memories(style, memories, variant_cases, min(limit, len(memories))),
        )
        frame = evaluate_multi_k(
            [memory.memory_id for memory in memories],
            [memory.text for memory in memories],
            variant_cases,
            {method: rankings},
            args.k_values,
        )
        return frame, timing

    if method == "OaMem":
        memories, remapped = build_oamem_store(exact_cases, base_by_id, distractors, seed)
        variant_cases = apply_query_variant(remapped, variant)

        def rank():
            semantic = vector_rank_structured(memories, variant_cases, min(limit, len(memories)))
            return rank_oamem(
                memories,
                variant_cases,
                semantic,
                min(limit, len(memories)),
                max_candidates=args.adaptive_budget,
            )

        rankings, timing = timed_rank(method, seed, variant, len(variant_cases), rank)
        frame = evaluate_multi_k(
            [memory.memory_id for memory in memories],
            [memory.text for memory in memories],
            variant_cases,
            {method: rankings},
            args.k_values,
        )
        return frame, timing

    raise ValueError(f"Unknown method: {method}")


def format_table(df: pd.DataFrame, columns: list[str]) -> str:
    local = df[columns].copy()
    for col in local.columns:
        if pd.api.types.is_float_dtype(local[col]):
            local[col] = local[col].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    return local.to_markdown(index=False)


def write_report(path: Path, summary: pd.DataFrame, timings: pd.DataFrame, metadata: dict[str, Any]) -> None:
    focus_k = metadata["focus_k"]
    overall = summary[(summary.operation == "overall") & (summary.k == focus_k)].sort_values(
        ["query_variant", "target_recall"],
        ascending=[True, False],
    )
    update = summary[(summary.operation == "UPDATE") & (summary.k == focus_k)].sort_values(
        ["query_variant", "target_recall"],
        ascending=[True, False],
    )
    add = summary[(summary.operation == "ADD") & (summary.k == focus_k)].sort_values(
        ["query_variant", "add_candidate_rate", "avg_context_tokens"],
        ascending=[True, True, True],
    )
    timing_focus = timings.groupby(["query_variant", "method"], dropna=False).agg(
        rank_total_s_mean=("rank_total_s", "mean"),
        rank_ms_per_case_mean=("rank_ms_per_case", "mean"),
    ).reset_index()

    lines = [
        "# Natural Update Retrieval Suite",
        "",
        "This no-API suite tests whether OaMem remains useful when the update query is no longer an exact copy of the original personal question.",
        "",
        "## Setup",
        "",
        f"- Seeds: {', '.join(map(str, metadata['seeds']))}",
        f"- Cases per seed: {metadata['cases']}",
        f"- Atomic distractors: {metadata['atomic_distractors']}",
        f"- Hard negatives per case: {metadata['hard_negatives_per_case']}",
        f"- Query variants: {', '.join(metadata['query_variants'])}",
        f"- Methods: {', '.join(metadata['methods'])}",
        f"- k values: {', '.join(map(str, metadata['k_values']))}",
        "",
        f"## Overall, k={focus_k}",
        "",
        format_table(
            overall,
            ["query_variant", "method", "target_recall", "avg_candidates", "avg_context_tokens", "mean_target_rank_when_hit"],
        ),
        "",
        f"## UPDATE, k={focus_k}",
        "",
        format_table(
            update,
            ["query_variant", "method", "target_recall", "avg_context_tokens", "mean_target_rank_when_hit"],
        ),
        "",
        f"## ADD Leakage, k={focus_k}",
        "",
        format_table(add, ["query_variant", "method", "add_candidate_rate", "avg_candidates", "avg_context_tokens"]),
        "",
        "## Ranking Time",
        "",
        format_table(timing_focus, ["query_variant", "method", "rank_total_s_mean", "rank_ms_per_case_mean"]),
        "",
        "## Reading",
        "",
        "- `exact_question` is the old controlled setting and should be treated as an oracle-slot mechanism check.",
        "- `cue2` and `natural` are better candidates for the main hard-update retrieval table.",
        "- `answer_only` is intentionally harsh: it tests whether answer similarity alone can recover the update target.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate(summary: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["query_variant", "method", "k", "operation"]
    metrics = [
        "target_recall",
        "add_candidate_rate",
        "avg_candidates",
        "avg_context_tokens",
        "mean_target_rank_when_hit",
    ]
    agg = summary.groupby(group_cols, dropna=False).agg(
        cases=("cases", "mean"),
        **{f"{metric}_mean": (metric, "mean") for metric in metrics},
        **{f"{metric}_std": (metric, "std") for metric in metrics},
    ).reset_index()
    # Compatibility columns for the report.
    for metric in metrics:
        agg[metric] = agg[f"{metric}_mean"]
    return agg


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_docs, base_cases = load_longmemeval(args.data_path, 0, args.doc_char_limit)
    frames: list[pd.DataFrame] = []
    timings: list[dict[str, Any]] = []
    store_meta: list[dict[str, Any]] = []

    for seed in args.seeds:
        exact_cases = build_cases(base_cases, args.cases, seed)
        selected_source_ids = {case.source_query_id for case in exact_cases}
        distractors, distractor_meta = build_atomic_distractors(
            raw_docs,
            base_cases,
            exact_cases,
            selected_source_ids,
            args,
            seed,
        )
        store_meta.append({"seed": seed, **distractor_meta})
        for variant in args.query_variants:
            for method in args.methods:
                print(f"seed={seed} variant={variant} method={method}", flush=True)
                frame, timing = evaluate_method(method, raw_docs, base_cases, exact_cases, variant, distractors, seed, args)
                frame.insert(0, "query_variant", variant)
                frame.insert(0, "seed", seed)
                frames.append(frame)
                timings.append(timing)

    raw_summary = pd.concat(frames, ignore_index=True)
    timing_df = pd.DataFrame(timings)
    metadata = {
        "data_path": str(args.data_path),
        "seeds": args.seeds,
        "cases": args.cases,
        "raw_distractors": args.raw_distractors,
        "atomic_distractors": args.atomic_distractors,
        "hard_negatives_per_case": args.hard_negatives_per_case,
        "query_variants": args.query_variants,
        "methods": args.methods,
        "k_values": args.k_values,
        "focus_k": 3 if 3 in args.k_values else min(args.k_values),
        "adaptive_budget": args.adaptive_budget,
        "store_meta": store_meta,
        "api_called": False,
    }
    return raw_summary, timing_df, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/longmemeval_s_cleaned.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_hard_update/natural_update"))
    parser.add_argument("--cases", type=int, default=500)
    parser.add_argument("--raw-distractors", type=int, default=10_000)
    parser.add_argument("--atomic-distractors", type=int, default=10_000)
    parser.add_argument("--hard-negatives-per-case", type=int, default=2)
    parser.add_argument("--seeds", type=parse_int_csv, default=parse_int_csv("11,23,41,61,67"))
    parser.add_argument("--query-variants", type=parse_csv, default=parse_csv("exact_question,cue5,cue2,natural,answer_only"))
    parser.add_argument("--methods", type=parse_csv, default=parse_csv("Raw RAG,Mem0,MemGPT,Zep,LangMem,OaMem"))
    parser.add_argument("--k-values", type=parse_int_csv, default=parse_int_csv("1,3,5,10"))
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--adaptive-budget", type=int, default=8)
    parser.add_argument("--tfidf-max-features", type=int, default=80_000)
    parser.add_argument("--keywords-per-doc", type=int, default=35)
    parser.add_argument("--query-terms", type=int, default=16)
    parser.add_argument("--keyword-weight", type=float, default=1.0)
    parser.add_argument("--tag-weight", type=float, default=0.18)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    unknown_methods = [method for method in args.methods if method not in METHOD_KINDS]
    unknown_variants = [variant for variant in args.query_variants if variant not in VARIANTS]
    if unknown_methods:
        raise SystemExit(f"Unknown methods: {unknown_methods}")
    if unknown_variants:
        raise SystemExit(f"Unknown query variants: {unknown_variants}")

    raw_summary, timings, metadata = run(args)
    summary = aggregate(raw_summary)
    raw_summary.to_csv(args.output_dir / "raw_summary.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    timings.to_csv(args.output_dir / "timings.csv", index=False)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(args.output_dir / "SUMMARY.md", summary, timings, metadata)

    focus_k = metadata["focus_k"]
    focus = summary[(summary.operation == "overall") & (summary.k == focus_k)].sort_values(
        ["query_variant", "target_recall"],
        ascending=[True, False],
    )
    print(f"\nOverall k={focus_k}")
    print(
        focus[
            ["query_variant", "method", "target_recall", "avg_context_tokens", "mean_target_rank_when_hit"]
        ].to_string(index=False)
    )
    print(f"\nWrote {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from data_core import (
    MemoryDoc,
    QueryCase,
    UpdateCase,
    approx_tokens,
    fact_memory,
    load_longmemeval,
    make_retrieval_rankings,
    new_memory_for_operation,
    select_balanced_cases,
)
from structured import (
    StructuredMemory,
    rank_structured_adaptive,
    rank_structured_index,
    structured_memory,
    vector_rank_structured,
)


NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?%?")
DATE_RE = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\b\d{4}\b|\b\d{1,2}[/-]\d{1,2}\b",
    re.IGNORECASE,
)
YES_NO_RE = re.compile(r"^(yes|no|true|false)\b", re.IGNORECASE)


def answer_type(question: str, answer: str) -> str:
    text = answer.strip()
    q = question.lower()
    lowered = text.lower()
    if not text:
        return "empty"
    if "not enough" in lowered or "insufficient" in lowered or "unknown" in lowered:
        return "insufficient"
    if YES_NO_RE.search(lowered):
        return "boolean"
    if NUMBER_RE.search(text) or any(phrase in q for phrase in ["how many", "what percentage", "count", "total"]):
        return "number"
    if DATE_RE.search(text) or any(word in q for word in ["when", "date", "time", "earliest", "latest"]):
        return "date_time"
    if any(word in q for word in ["where", "city", "country", "address", "location"]):
        return "location"
    if any(word in q for word in ["who", "name"]):
        return "person"
    if any(word in q for word in ["prefer", "favorite", "recommend", "like", "advice"]):
        return "preference"
    return "free_text"


def build_answer_buckets(cases: list[QueryCase]) -> dict[str, list[QueryCase]]:
    buckets: dict[str, list[QueryCase]] = {}
    for case in cases:
        if not case.answer:
            continue
        buckets.setdefault(answer_type(case.question, case.answer), []).append(case)
    return {key: value for key, value in buckets.items() if len(value) >= 2}


def choose_same_type_answer(case: QueryCase, buckets: dict[str, list[QueryCase]], rng: random.Random) -> str:
    bucket = buckets.get(answer_type(case.question, case.answer), [])
    candidates = [other for other in bucket if other.query_id != case.query_id and other.answer != case.answer]
    if not candidates:
        return case.answer
    return rng.choice(candidates).answer


def build_type_consistent_cases(base_cases: list[QueryCase], total_cases: int, seed: int) -> list[UpdateCase]:
    rng = random.Random(seed)
    buckets = build_answer_buckets(base_cases)
    selectable = [
        case
        for case in base_cases
        if case.answer and case.relevant_doc_ids and answer_type(case.question, case.answer) in buckets
    ]
    selected = select_balanced_cases(selectable, total_cases, seed)
    update_cases: list[UpdateCase] = []

    for i, case in enumerate(selected):
        operation = ("ADD", "UPDATE", "DELETE", "NOOP")[i % 4]
        target_id = None if operation == "ADD" else f"target_{case.query_id}_{operation.lower()}"
        new_answer = case.answer
        if operation == "UPDATE":
            new_answer = choose_same_type_answer(case, buckets, rng)
        update_cases.append(
            UpdateCase(
                case_id=f"tc_{i:04d}_{operation.lower()}",
                source_query_id=case.query_id,
                source_question_type=case.question_type,
                new_memory=new_memory_for_operation(operation, case.question, new_answer),
                gold_operation=operation,
                gold_target_id=target_id,
                gold_target_text=None,
                question=case.question,
                gold_answer=new_answer,
            )
        )
    return update_cases


def build_type_consistent_raw_store(
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    total_cases: int,
    distractors: int,
    seed: int,
) -> tuple[list[MemoryDoc], list[UpdateCase]]:
    rng = random.Random(seed)
    raw_by_id = {doc.doc_id: doc for doc in raw_docs}
    cases = build_type_consistent_cases(base_cases, total_cases, seed)
    base_by_id = {case.query_id: case for case in base_cases}
    memory_docs: list[MemoryDoc] = []
    used_source_docs: set[str] = set()
    remapped: list[UpdateCase] = []

    for case in cases:
        target_text = None
        if case.gold_operation != "ADD":
            source = base_by_id[case.source_query_id]
            source_id = next((doc_id for doc_id in source.relevant_doc_ids if doc_id in raw_by_id), None)
            if source_id is None:
                continue
            used_source_docs.add(source_id)
            target_text = raw_by_id[source_id].text
            memory_docs.append(MemoryDoc(doc_id=case.gold_target_id or "", text=target_text, date=raw_by_id[source_id].date))
        remapped.append(replace(case, gold_target_text=target_text))

    distractor_pool = [doc for doc in raw_docs if doc.doc_id not in used_source_docs]
    rng.shuffle(distractor_pool)
    for doc in distractor_pool[:distractors]:
        memory_docs.append(MemoryDoc(doc_id=f"distractor_{doc.doc_id}", text=doc.text, date=doc.date))
    rng.shuffle(memory_docs)
    return memory_docs, remapped


def build_type_consistent_atomic_store(
    base_cases: list[QueryCase],
    total_cases: int,
    distractors: int,
    seed: int,
) -> tuple[list[StructuredMemory], list[UpdateCase]]:
    rng = random.Random(seed)
    cases = build_type_consistent_cases(base_cases, total_cases, seed)
    base_by_id = {case.query_id: case for case in base_cases}
    selected_source_ids = {case.source_query_id for case in cases}
    memories: list[StructuredMemory] = []
    remapped: list[UpdateCase] = []

    for case in cases:
        target_id = None
        target_text = None
        if case.gold_operation != "ADD":
            source = base_by_id[case.source_query_id]
            target_id = f"atom_{case.case_id}"
            memory = structured_memory(target_id, source.question, source.answer)
            memories.append(memory)
            target_text = memory.text
        remapped.append(replace(case, gold_target_id=target_id, gold_target_text=target_text))

    distractor_pool = [case for case in base_cases if case.query_id not in selected_source_ids and case.answer]
    rng.shuffle(distractor_pool)
    for case in distractor_pool[:distractors]:
        memories.append(structured_memory(f"atom_distractor_{case.query_id}", case.question, case.answer))
    rng.shuffle(memories)
    return memories, remapped


def unique_merge(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    merged: list[int] = []
    seen: set[int] = set()
    for ranking in (first, second):
        for item in ranking:
            idx = int(item)
            if idx not in seen:
                seen.add(idx)
                merged.append(idx)
    return np.array(merged, dtype=np.int64)


def evaluate_rankings(
    memory_ids: list[str],
    memory_texts: list[str],
    update_cases: list[UpdateCase],
    rankings_by_method: dict[str, list[np.ndarray]],
    k: int,
) -> pd.DataFrame:
    token_by_idx = np.array([approx_tokens(text) for text in memory_texts], dtype=float)
    rows: list[dict] = []
    for method, rankings in rankings_by_method.items():
        for operation in ["overall", "ADD", "UPDATE", "DELETE", "NOOP"]:
            selected = [
                i
                for i, case in enumerate(update_cases)
                if operation == "overall" or case.gold_operation == operation
            ]
            hits: list[float] = []
            candidate_counts: list[int] = []
            token_costs: list[float] = []
            stale_false_positive = []
            for i in selected:
                case = update_cases[i]
                budget = k * 2 if "union" in method.lower() else k
                retrieved = [int(x) for x in rankings[i][:budget]]
                retrieved_ids = [memory_ids[idx] for idx in retrieved]
                candidate_counts.append(len(set(retrieved)))
                token_costs.append(float(token_by_idx[list(dict.fromkeys(retrieved))].sum()) if retrieved else 0.0)
                if case.gold_operation == "ADD":
                    stale_false_positive.append(float(bool(retrieved)))
                else:
                    hits.append(float(case.gold_target_id in set(retrieved_ids)))
            rows.append(
                {
                    "method": method,
                    "operation": operation,
                    "cases": len(selected),
                    "target_recall": float(np.mean(hits)) if hits else np.nan,
                    "add_candidate_rate": float(np.mean(stale_false_positive)) if stale_false_positive else np.nan,
                    "avg_candidates": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
                    "avg_context_tokens": float(np.mean(token_costs)) if token_costs else 0.0,
                }
            )
    return pd.DataFrame(rows)


def run_raw(raw_docs, base_cases, args) -> pd.DataFrame:
    memory_docs, cases = build_type_consistent_raw_store(
        raw_docs,
        base_cases,
        args.cases,
        args.distractors,
        args.seed,
    )
    rankings = make_retrieval_rankings(memory_docs, cases, args)
    summary = evaluate_rankings(
        [doc.doc_id for doc in memory_docs],
        [doc.text for doc in memory_docs],
        cases,
        {f"Raw-{method}": value for method, value in rankings.items()},
        args.k,
    )
    summary["memory_setting"] = "raw-session"
    return summary


def run_atomic(base_cases, args) -> pd.DataFrame:
    memories, cases = build_type_consistent_atomic_store(base_cases, args.cases, args.distractors, args.seed)
    limit = min(max(args.k * 4, args.adaptive_budget * 2), len(memories))
    vector_rankings = vector_rank_structured(memories, cases, limit)
    structured_rankings = rank_structured_index(memories, cases, limit)
    adaptive_rankings = rank_structured_adaptive(vector_rankings, structured_rankings, cases, args.adaptive_budget)
    union_rankings = [unique_merge(s, v) for s, v in zip(structured_rankings, vector_rankings)]
    summary = evaluate_rankings(
        [memory.memory_id for memory in memories],
        [memory.text for memory in memories],
        cases,
        {
            "Atomic-vector": vector_rankings,
            "Atomic-update-key-index": structured_rankings,
            "Atomic-index-vector-union": union_rankings,
            "Operation-aware-adaptive": adaptive_rankings,
        },
        args.k,
    )
    summary["memory_setting"] = "improved-atomic-structured"
    return summary


def write_report(path: Path, summary: pd.DataFrame, metadata: dict) -> None:
    def table(df: pd.DataFrame) -> str:
        local = df.copy()
        for col in ["target_recall", "add_candidate_rate", "avg_candidates", "avg_context_tokens"]:
            if col in local:
                local[col] = local[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
        return local.to_markdown(index=False)

    overall = summary[summary.operation == "overall"].sort_values(["memory_setting", "target_recall"], ascending=[True, False])
    by_update = summary[summary.operation == "UPDATE"].sort_values(["memory_setting", "target_recall"], ascending=[True, False])
    lines = [
        "# Type-Consistent UPDATE Benchmark",
        "",
        "This benchmark fixes the earlier synthetic UPDATE weakness by sampling old/new answers from the same answer-type bucket.",
        "",
        "## Setup",
        "",
        f"- Cases: {metadata['cases']}",
        f"- Distractors: {metadata['distractors']}",
        f"- k: {metadata['k']}",
        f"- Adaptive budget: {metadata['adaptive_budget']}",
        "",
        "## Overall",
        "",
        table(overall),
        "",
        "## UPDATE Slice",
        "",
        table(by_update),
        "",
        "## Notes",
        "",
        "- `target_recall` excludes ADD because ADD has no old target memory.",
        "- `add_candidate_rate` measures whether retrieval still sends candidates to the controller for ADD cases.",
        "- This is a no-API benchmark intended to make the later LLM-as-Judge UPDATE evaluation cleaner.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/longmemeval_s_cleaned.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/scratch/update_cases"))
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--distractors", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--k", type=int, default=10)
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
    summary = pd.concat([run_raw(raw_docs, base_cases, args), run_atomic(base_cases, args)], ignore_index=True)
    summary.to_csv(args.output_dir / "type_consistent_update_summary.csv", index=False)
    metadata = {
        "cases": args.cases,
        "distractors": args.distractors,
        "k": args.k,
        "adaptive_budget": args.adaptive_budget,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(args.output_dir / "type_consistent_update_report.md", summary, metadata)
    print(summary[summary.operation.isin(["overall", "UPDATE"])].to_string(index=False))
    print(f"Wrote {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

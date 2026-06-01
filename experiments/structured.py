from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from data_core import (
    MemoryDoc,
    UpdateCase,
    approx_tokens,
    build_update_dataset,
    fact_memory,
    load_longmemeval,
    make_retrieval_rankings,
    rank_vector_scores,
)


TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+'-]{2,}")
QUESTION_RE = re.compile(r'personal question:\s*"([^"]+)"', re.IGNORECASE)


@dataclass(frozen=True)
class StructuredMemory:
    memory_id: str
    text: str
    keywords: tuple[str, ...]
    tags: tuple[str, ...]
    update_keys: tuple[str, ...]
    status: str = "active"


def normalize_token(token: str) -> str:
    return token.lower().strip("'\".,:;!?()[]{}")


def tokenize(text: str) -> list[str]:
    return [
        normalize_token(token)
        for token in TOKEN_RE.findall(text)
        if normalize_token(token) and normalize_token(token) not in ENGLISH_STOP_WORDS
    ]


def extract_personal_question(text: str) -> str:
    match = QUESTION_RE.search(text)
    return match.group(1) if match else text


def infer_operation(new_memory: str) -> str:
    lowered = new_memory.lower()
    if "updated/corrected" in lowered or "should now be" in lowered:
        return "UPDATE"
    if "forget" in lowered or "remove" in lowered:
        return "DELETE"
    if "confirmed" in lowered:
        return "NOOP"
    return "ADD"


def infer_tags_from_text(text: str) -> tuple[str, ...]:
    lowered = text.lower()
    tags: set[str] = set()
    if any(word in lowered for word in ["prefer", "favorite", "like", "recommend", "should i"]):
        tags.add("preference")
    if any(word in lowered for word in ["when", "first", "last", "before", "after", "date", "time"]):
        tags.add("temporal")
    if any(word in lowered for word in ["forget", "remove", "delete"]):
        tags.add("deletion_request")
    if any(word in lowered for word in ["updated", "corrected", "now", "current"]):
        tags.add("status_update")
    if any(word in lowered for word in ["how many", "count", "total"]):
        tags.add("quantity_fact")
    if not tags:
        tags.add("personal_fact")
    return tuple(sorted(tags))


def make_update_keys(question: str, tags: tuple[str, ...], max_terms: int = 8) -> tuple[str, ...]:
    tokens = tokenize(question)
    salient = [token for token in tokens if len(token) > 3]
    keys: list[str] = []

    # Slot keys approximate the fact slot that future updates should collide with.
    for token in salient[:max_terms]:
        keys.append(f"slot:{token}")
    for left, right in zip(salient, salient[1:]):
        keys.append(f"slot:{left}_{right}")
    for tag in tags:
        keys.append(f"tag:{tag}")

    if question.strip():
        compact = "_".join(salient[:5])
        if compact:
            keys.append(f"question:{compact}")

    deduped: list[str] = []
    seen: set[str] = set()
    for key in keys:
        if key not in seen:
            seen.add(key)
            deduped.append(key)
    return tuple(deduped)


def make_keywords(text: str, max_terms: int = 16) -> tuple[str, ...]:
    counts = Counter(tokenize(text))
    return tuple(term for term, _count in counts.most_common(max_terms))


def structured_memory(memory_id: str, question: str, answer: str, status: str = "active") -> StructuredMemory:
    text = fact_memory(question, answer)
    tags = infer_tags_from_text(question)
    return StructuredMemory(
        memory_id=memory_id,
        text=text,
        keywords=make_keywords(f"{question} {answer}"),
        tags=tags,
        update_keys=make_update_keys(question, tags),
        status=status,
    )


def structured_query(new_memory: str):
    question = extract_personal_question(new_memory)
    tags = infer_tags_from_text(new_memory)
    return {
        "operation": infer_operation(new_memory),
        "question": question,
        "keywords": make_keywords(new_memory),
        "tags": tags,
        "update_keys": make_update_keys(question, tags),
    }


def build_structured_atomic_store(
    raw_docs: list[MemoryDoc],
    base_cases,
    total_cases: int,
    distractors: int,
    seed: int,
) -> tuple[list[StructuredMemory], list[UpdateCase]]:
    _session_docs, update_cases = build_update_dataset(
        raw_docs,
        base_cases,
        total_cases,
        distractors,
        seed,
        "session",
    )
    base_by_id = {case.query_id: case for case in base_cases}
    selected_source_ids = {case.source_query_id for case in update_cases}
    rng = random.Random(seed)

    memories: list[StructuredMemory] = []
    remapped_cases: list[UpdateCase] = []
    for case in update_cases:
        target_id = None
        target_text = None
        if case.gold_operation != "ADD":
            source = base_by_id[case.source_query_id]
            target_id = f"atom_{case.case_id}"
            memory = structured_memory(target_id, source.question, source.answer)
            memories.append(memory)
            target_text = memory.text
        remapped_cases.append(
            UpdateCase(
                case_id=case.case_id,
                source_query_id=case.source_query_id,
                source_question_type=case.source_question_type,
                new_memory=case.new_memory,
                gold_operation=case.gold_operation,
                gold_target_id=target_id,
                gold_target_text=target_text,
                question=case.question,
                gold_answer=case.gold_answer,
            )
        )

    distractor_pool = [case for case in base_cases if case.query_id not in selected_source_ids and case.answer]
    rng.shuffle(distractor_pool)
    for case in distractor_pool[:distractors]:
        memories.append(structured_memory(f"atom_distractor_{case.query_id}", case.question, case.answer))
    rng.shuffle(memories)
    return memories, remapped_cases


def build_structured_indices(memories: list[StructuredMemory]):
    keyword_index: dict[str, list[int]] = defaultdict(list)
    tag_index: dict[str, list[int]] = defaultdict(list)
    update_key_index: dict[str, list[int]] = defaultdict(list)
    for idx, memory in enumerate(memories):
        if memory.status != "active":
            continue
        for keyword in memory.keywords:
            keyword_index[keyword].append(idx)
        for tag in memory.tags:
            tag_index[tag].append(idx)
        for key in memory.update_keys:
            update_key_index[key].append(idx)
    return keyword_index, tag_index, update_key_index


def rank_from_scores(scores: Counter[int], limit: int) -> np.ndarray:
    return np.array([idx for idx, _score in scores.most_common(limit)], dtype=np.int64)


def rank_structured_index(
    memories: list[StructuredMemory],
    update_cases: list[UpdateCase],
    limit: int,
):
    keyword_index, tag_index, update_key_index = build_structured_indices(memories)
    rankings: list[np.ndarray] = []
    for case in update_cases:
        query = structured_query(case.new_memory)
        scores: Counter[int] = Counter()
        for key in query["update_keys"]:
            for idx in update_key_index.get(key, ()):
                scores[idx] += 4.0
        for keyword in query["keywords"]:
            for idx in keyword_index.get(keyword, ()):
                scores[idx] += 1.0
        for tag in query["tags"]:
            for idx in tag_index.get(tag, ()):
                scores[idx] += 0.6
        rankings.append(rank_from_scores(scores, limit))
    return rankings


def rank_structured_adaptive(
    vector_rankings: list[np.ndarray],
    structured_rankings: list[np.ndarray],
    update_cases: list[UpdateCase],
    max_candidates: int,
):
    rankings: list[np.ndarray] = []
    for case, vector_rank, structured_rank in zip(update_cases, vector_rankings, structured_rankings):
        operation = infer_operation(case.new_memory)
        if operation == "ADD":
            vector_budget, structured_budget = 2, 2
        elif operation == "UPDATE":
            vector_budget, structured_budget = 4, 6
        elif operation == "DELETE":
            vector_budget, structured_budget = 3, 6
        else:
            vector_budget, structured_budget = 4, 4

        merged: list[int] = []
        seen: set[int] = set()
        for ranking, budget in ((structured_rank, structured_budget), (vector_rank, vector_budget)):
            for item in ranking[:budget]:
                idx = int(item)
                if idx in seen:
                    continue
                seen.add(idx)
                merged.append(idx)
                if len(merged) >= max_candidates:
                    break
            if len(merged) >= max_candidates:
                break
        rankings.append(np.array(merged, dtype=np.int64))
    return rankings


def vector_rank_structured(memories: list[StructuredMemory], update_cases: list[UpdateCase], limit: int):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        max_features=80_000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    doc_matrix = vectorizer.fit_transform([memory.text for memory in memories])
    query_matrix = vectorizer.transform([case.new_memory for case in update_cases])
    return rank_vector_scores(query_matrix, doc_matrix, limit)


def evaluate_rankings(memory_ids: list[str], memory_texts: list[str], update_cases: list[UpdateCase], rankings_by_method, k_values):
    token_by_idx = np.array([approx_tokens(text) for text in memory_texts], dtype=np.float64)
    rows = []
    for method, rankings in rankings_by_method.items():
        for k in k_values:
            for operation in ["overall", "UPDATE", "DELETE", "NOOP"]:
                selected = [
                    i
                    for i, case in enumerate(update_cases)
                    if case.gold_operation != "ADD"
                    and (operation == "overall" or case.gold_operation == operation)
                ]
                if not selected:
                    continue
                hits = []
                token_costs = []
                candidate_counts = []
                ranks = []
                for i in selected:
                    case = update_cases[i]
                    budget = k * 2 if "Index+Vector/Union" in method else k
                    retrieved = [int(x) for x in rankings[i][:budget]]
                    retrieved_ids = [memory_ids[idx] for idx in retrieved]
                    hit = case.gold_target_id in set(retrieved_ids)
                    hits.append(float(hit))
                    candidate_counts.append(len(set(retrieved)))
                    token_costs.append(float(token_by_idx[list(dict.fromkeys(retrieved))].sum()) if retrieved else 0.0)
                    rank = 0
                    for position, memory_id in enumerate(retrieved_ids, start=1):
                        if memory_id == case.gold_target_id:
                            rank = position
                            break
                    ranks.append(rank)
                rows.append(
                    {
                        "method": method,
                        "operation": operation,
                        "k": k,
                        "cases": len(selected),
                        "target_recall": float(np.mean(hits)),
                        "avg_candidates": float(np.mean(candidate_counts)),
                        "avg_context_tokens": float(np.mean(token_costs)),
                        "mean_target_rank_when_hit": float(np.mean([r for r in ranks if r > 0]))
                        if any(r > 0 for r in ranks)
                        else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def run_raw_session_baseline(raw_docs, base_cases, args):
    memory_docs, update_cases = build_update_dataset(
        raw_docs,
        base_cases,
        args.cases,
        args.distractors,
        args.seed,
        "session",
    )
    retrieval_args = argparse.Namespace(**vars(args))
    retrieval_args.k = max(args.k) * 2
    rankings = make_retrieval_rankings(memory_docs, update_cases, retrieval_args)
    memory_ids = [doc.doc_id for doc in memory_docs]
    memory_texts = [doc.text for doc in memory_docs]
    summary = evaluate_rankings(memory_ids, memory_texts, update_cases, rankings, args.k)
    summary["memory_setting"] = "raw-session"
    return summary


def run_improved_atomic(raw_docs, base_cases, args):
    memories, update_cases = build_structured_atomic_store(
        raw_docs,
        base_cases,
        args.cases,
        args.distractors,
        args.seed,
    )
    limit = max(args.k) * 2
    vector_rankings = vector_rank_structured(memories, update_cases, limit)
    structured_rankings = rank_structured_index(memories, update_cases, limit)
    adaptive_rankings = rank_structured_adaptive(
        vector_rankings,
        structured_rankings,
        update_cases,
        args.adaptive_budget,
    )
    rankings = {
        "Atomic-vector": vector_rankings,
        "Atomic-update-key-index": structured_rankings,
        "Operation-aware-adaptive": adaptive_rankings,
    }
    summary = evaluate_rankings(
        [memory.memory_id for memory in memories],
        [memory.text for memory in memories],
        update_cases,
        rankings,
        args.k,
    )
    summary["memory_setting"] = "improved-atomic-structured"
    return summary


def write_report(path: Path, summary: pd.DataFrame, metadata: dict):
    focus = metadata["focus_k"]

    def md_table(df, cols):
        local = df[cols].copy()
        for col in ["target_recall", "avg_candidates", "avg_context_tokens", "mean_target_rank_when_hit"]:
            if col in local:
                local[col] = local[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
        return local.to_markdown(index=False)

    focus_df = summary[(summary.operation == "overall") & (summary.k == focus)].sort_values(
        ["memory_setting", "target_recall"], ascending=[True, False]
    )
    by_op = summary[summary.k == focus].sort_values(
        ["memory_setting", "operation", "target_recall"], ascending=[True, True, False]
    )
    sweep = summary[summary.operation == "overall"].sort_values(["memory_setting", "method", "k"])
    cols = [
        "memory_setting",
        "method",
        "k",
        "cases",
        "target_recall",
        "avg_candidates",
        "avg_context_tokens",
        "mean_target_rank_when_hit",
    ]
    lines = [
        "# Improved Architecture Experiment",
        "",
        "This experiment evaluates the proposed improved structure:",
        "",
        "- raw conversation is compressed into atomic memories;",
        "- each memory carries keywords, tags, update_keys, and status;",
        "- retrieval is operation-aware for ADD / UPDATE / DELETE / NOOP;",
        "- adaptive union controls candidate count and context cost.",
        "",
        "## Setup",
        "",
        f"- Cases: {metadata['cases']}",
        f"- Distractors: {metadata['distractors']}",
        f"- Focus K: {focus}",
        f"- Adaptive budget: {metadata['adaptive_budget']}",
        "",
        "## Focus-K Results",
        "",
        md_table(focus_df, cols),
        "",
        "## By Operation",
        "",
        md_table(by_op, ["operation", *cols]),
        "",
        "## K Sweep",
        "",
        md_table(sweep, cols),
        "",
        "## Interpretation",
        "",
        "- The improved architecture should be compared against raw-session retrieval, not against oracle atomic retrieval alone.",
        "- If operation-aware adaptive retrieval keeps recall high with fewer tokens, it directly addresses the Union context-cost tradeoff.",
        "- UPDATE is the hardest operation because the old and new values intentionally conflict.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/longmemeval_s_cleaned.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/scratch/structured"))
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--distractors", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    parser.add_argument("--focus-k", type=int, default=10)
    parser.add_argument("--adaptive-budget", type=int, default=8)
    parser.add_argument("--tfidf-max-features", type=int, default=100_000)
    parser.add_argument("--keywords-per-doc", type=int, default=45)
    parser.add_argument("--query-terms", type=int, default=20)
    parser.add_argument("--keyword-weight", type=float, default=1.0)
    parser.add_argument("--tag-weight", type=float, default=0.18)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_docs, base_cases = load_longmemeval(args.data_path, 0, args.doc_char_limit)
    frames = [
        run_raw_session_baseline(raw_docs, base_cases, args),
        run_improved_atomic(raw_docs, base_cases, args),
    ]
    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv(args.output_dir / "improved_architecture_summary.csv", index=False)
    metadata = {
        "cases": args.cases,
        "distractors": args.distractors,
        "k": args.k,
        "focus_k": args.focus_k,
        "adaptive_budget": args.adaptive_budget,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(args.output_dir / "improved_architecture_report.md", summary, metadata)
    print(
        summary[(summary.operation == "overall") & (summary.k == args.focus_k)]
        .sort_values(["memory_setting", "target_recall"], ascending=[True, False])
        .to_string(index=False)
    )
    print(f"Wrote {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

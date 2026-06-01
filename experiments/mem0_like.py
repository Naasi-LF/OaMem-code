from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from data_core import (
    MemoryDoc,
    UpdateCase,
    approx_tokens,
    chat_json,
    exact_target_match,
    extract_operation,
    extract_target,
    load_longmemeval,
    summarize_update_rows,
    usage_dict,
)
from structured import (
    StructuredMemory,
    extract_personal_question,
    infer_operation,
    make_keywords,
    rank_structured_adaptive,
    rank_structured_index,
    structured_memory,
    vector_rank_structured,
)
from llm_judge import (
    apply_add_prior_guard,
    canonicalize_target_reference,
    decide_update_with_retries,
    format_structured_candidates,
    judge_update_operation_target_only,
    normalize_question_text,
)
from update_cases import (
    build_type_consistent_cases,
    build_type_consistent_atomic_store,
)


WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+'-]*")
RELATION_TERMS = {
    "aunt",
    "boyfriend",
    "brother",
    "child",
    "cousin",
    "dad",
    "daughter",
    "father",
    "friend",
    "girlfriend",
    "grandfather",
    "grandmother",
    "husband",
    "mom",
    "mother",
    "nephew",
    "niece",
    "partner",
    "sister",
    "son",
    "uncle",
    "wife",
}


@dataclass(frozen=True)
class Mem0StyleMemory:
    memory_id: str
    memory: str
    categories: tuple[str, ...]
    entities: tuple[str, ...]


@dataclass(frozen=True)
class MethodBundle:
    method: str
    family: str
    update_cases: list[UpdateCase]
    candidate_text_by_id: dict[str, str]
    get_context: Any


def normalize_token(token: str) -> str:
    return token.lower().strip("'\".,:;!?()[]{}")


def tokens(text: str) -> list[str]:
    return [
        normalize_token(token)
        for token in WORD_RE.findall(text)
        if normalize_token(token) and normalize_token(token) not in ENGLISH_STOP_WORDS
    ]


def infer_categories(question: str, answer: str) -> tuple[str, ...]:
    lowered = f"{question} {answer}".lower()
    categories: set[str] = {"personal_fact"}
    if any(word in lowered for word in ["prefer", "favorite", "like", "love", "recommend"]):
        categories.add("preference")
    if any(word in lowered for word in ["when", "date", "time", "before", "after", "first", "last"]):
        categories.add("temporal")
    if any(word in lowered for word in ["where", "city", "country", "address", "location"]):
        categories.add("location")
    if any(word in lowered for word in RELATION_TERMS):
        categories.add("relationship")
    if any(word in lowered for word in ["how many", "count", "total", "number"]):
        categories.add("quantity_fact")
    return tuple(sorted(categories))


def extract_entities(text: str) -> tuple[str, ...]:
    found: list[str] = []
    for token in tokens(text):
        if token in RELATION_TERMS or len(token) >= 5:
            found.append(token)
    seen: set[str] = set()
    deduped: list[str] = []
    for item in found:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return tuple(deduped[:18])


def make_mem0_memory(memory_id: str, question: str, answer: str) -> Mem0StyleMemory:
    # Mem0-style baseline stores concise natural-language memories with categories/entities,
    # but deliberately has no update_keys, status lifecycle, or operation-specific budget.
    memory = f"User memory: for the personal question \"{question}\", the stored answer is \"{answer}\"."
    return Mem0StyleMemory(
        memory_id=memory_id,
        memory=memory,
        categories=infer_categories(question, answer),
        entities=extract_entities(f"{question} {answer}"),
    )


def build_mem0_style_store(base_cases, total_cases: int, distractors: int, seed: int):
    cases = build_type_consistent_cases(base_cases, total_cases, seed)
    base_by_id = {case.query_id: case for case in base_cases}
    selected_source_ids = {case.source_query_id for case in cases}
    rng = np.random.default_rng(seed)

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

    distractor_pool = [case for case in base_cases if case.query_id not in selected_source_ids and case.answer]
    order = rng.permutation(len(distractor_pool))
    for idx in order[:distractors]:
        case = distractor_pool[int(idx)]
        memories.append(make_mem0_memory(f"mem0_distractor_{case.query_id}", case.question, case.answer))
    rng.shuffle(memories)
    return memories, remapped


def top_order(scores: np.ndarray, limit: int) -> np.ndarray:
    if len(scores) <= limit:
        return np.argsort(-scores)
    top = np.argpartition(-scores, limit - 1)[:limit]
    return top[np.argsort(-scores[top])]


def rrf_fuse(rankings: list[np.ndarray], limit: int, rrf_k: int = 60) -> list[np.ndarray]:
    fused: list[np.ndarray] = []
    for per_query in zip(*rankings):
        scores: Counter[int] = Counter()
        for ranking in per_query:
            for rank, idx in enumerate(ranking, start=1):
                scores[int(idx)] += 1.0 / (rrf_k + rank)
        fused.append(np.array([idx for idx, _ in scores.most_common(limit)], dtype=np.int64))
    return fused


def rank_mem0_style(memories: list[Mem0StyleMemory], update_cases: list[UpdateCase], limit: int):
    memory_texts = [memory.memory for memory in memories]
    query_texts = [case.new_memory for case in update_cases]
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
    doc_matrix = vectorizer.fit_transform(memory_texts)
    query_matrix = vectorizer.transform(query_texts)

    semantic_rankings: list[np.ndarray] = []
    for row_idx in range(query_matrix.shape[0]):
        scores = query_matrix.getrow(row_idx) @ doc_matrix.T
        semantic_rankings.append(top_order(np.asarray(scores.toarray()).ravel(), min(limit, len(memories))))

    memory_keywords = [set(make_keywords(memory.memory, max_terms=24)) for memory in memories]
    memory_categories = [set(memory.categories) for memory in memories]
    memory_entities = [set(memory.entities) for memory in memories]
    keyword_rankings: list[np.ndarray] = []
    entity_rankings: list[np.ndarray] = []
    for case in update_cases:
        query_keywords = set(make_keywords(case.new_memory, max_terms=24))
        query_categories = set(infer_categories(case.question, case.gold_answer))
        query_entities = set(extract_entities(case.new_memory))
        keyword_scores = np.zeros(len(memories), dtype=np.float32)
        entity_scores = np.zeros(len(memories), dtype=np.float32)
        for idx in range(len(memories)):
            keyword_scores[idx] = len(query_keywords & memory_keywords[idx]) + 0.4 * len(
                query_categories & memory_categories[idx]
            )
            entity_scores[idx] = len(query_entities & memory_entities[idx])
        keyword_rankings.append(top_order(keyword_scores, min(limit, len(memories))))
        entity_rankings.append(top_order(entity_scores, min(limit, len(memories))))

    fused = rrf_fuse([semantic_rankings, keyword_rankings, entity_rankings], min(limit, len(memories)))
    return fused


def format_mem0_candidates(memories: list[Mem0StyleMemory], ranking: np.ndarray, k: int):
    pieces: list[str] = []
    ids: list[str] = []
    for rank, idx in enumerate(ranking[:k], start=1):
        memory = memories[int(idx)]
        ids.append(memory.memory_id)
        pieces.append(
            f"[{rank}] memory_id={memory.memory_id}\n"
            f"memory={memory.memory}\n"
            f"categories={', '.join(memory.categories)}\n"
            f"entities={', '.join(memory.entities[:10])}"
        )
    return "\n\n".join(pieces), ids


def extract_question_generic(text: str) -> str:
    question = extract_personal_question(text)
    if question != text:
        return question
    match = re.search(r'personal question\s*"?[: ]\s*"([^"]+)"', text, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    match = re.search(r'personal question \\"([^"]+)\\"', text, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    return text


def apply_operation_prior_guard(
    new_memory: str,
    predicted_operation: str,
    predicted_target: str | None,
    candidate_text_by_id: dict[str, str],
    candidate_ids: list[str],
) -> tuple[str, str | None, bool, str]:
    expected_operation = infer_operation(new_memory)
    if expected_operation == "ADD" or predicted_operation == expected_operation:
        return predicted_operation, predicted_target, False, ""
    if expected_operation not in {"UPDATE", "DELETE", "NOOP"}:
        return predicted_operation, predicted_target, False, ""

    query_question = normalize_question_text(extract_question_generic(new_memory))
    if not query_question:
        return predicted_operation, predicted_target, False, ""
    for candidate_id in candidate_ids:
        candidate_text = candidate_text_by_id.get(candidate_id, "")
        candidate_question = normalize_question_text(extract_question_generic(candidate_text))
        if candidate_question and candidate_question == query_question:
            return expected_operation, candidate_id, True, f"operation_prior_same_question_{expected_operation.lower()}"
    return predicted_operation, predicted_target, False, ""


def evaluate_retrieval(memory_ids: list[str], memory_texts: list[str], update_cases: list[UpdateCase], rankings, k: int):
    token_by_idx = np.array([approx_tokens(text) for text in memory_texts], dtype=float)
    rows: list[dict[str, Any]] = []
    for method, method_rankings in rankings.items():
        for operation in ["overall", "ADD", "UPDATE", "DELETE", "NOOP"]:
            selected = [
                i
                for i, case in enumerate(update_cases)
                if operation == "overall" or case.gold_operation == operation
            ]
            hits: list[float] = []
            add_candidate_rate: list[float] = []
            candidate_counts: list[float] = []
            token_costs: list[float] = []
            for idx in selected:
                case = update_cases[idx]
                retrieved = list(dict.fromkeys(int(x) for x in method_rankings[idx][:k]))
                retrieved_ids = [memory_ids[item] for item in retrieved]
                candidate_counts.append(float(len(retrieved)))
                token_costs.append(float(token_by_idx[retrieved].sum()) if retrieved else 0.0)
                if case.gold_operation == "ADD":
                    add_candidate_rate.append(float(bool(retrieved)))
                else:
                    hits.append(float(case.gold_target_id in set(retrieved_ids)))
            rows.append(
                {
                    "method": method,
                    "operation": operation,
                    "cases": len(selected),
                    "target_recall": float(np.mean(hits)) if hits else np.nan,
                    "add_candidate_rate": float(np.mean(add_candidate_rate)) if add_candidate_rate else np.nan,
                    "avg_candidates": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
                    "avg_context_tokens": float(np.mean(token_costs)) if token_costs else 0.0,
                }
            )
    return pd.DataFrame(rows)


def build_retrieval_comparison(base_cases, args):
    mem0_memories, mem0_cases = build_mem0_style_store(base_cases, args.retrieval_cases, args.distractors, args.seed)
    mem0_rankings = rank_mem0_style(mem0_memories, mem0_cases, max(args.k * 4, args.adaptive_budget * 2))
    mem0_summary = evaluate_retrieval(
        [memory.memory_id for memory in mem0_memories],
        [memory.memory for memory in mem0_memories],
        mem0_cases,
        {"Mem0-style Search": mem0_rankings},
        args.k,
    )
    mem0_summary["family"] = "Mem0-style"

    bimem_memories, bimem_cases = build_type_consistent_atomic_store(
        base_cases, args.retrieval_cases, args.distractors, args.seed
    )
    limit = min(max(args.k * 4, args.adaptive_budget * 2), len(bimem_memories))
    vector_rankings = vector_rank_structured(bimem_memories, bimem_cases, limit)
    structured_rankings = rank_structured_index(bimem_memories, bimem_cases, limit)
    adaptive_rankings = rank_structured_adaptive(vector_rankings, structured_rankings, bimem_cases, args.adaptive_budget)
    bimem_summary = evaluate_retrieval(
        [memory.memory_id for memory in bimem_memories],
        [memory.text for memory in bimem_memories],
        bimem_cases,
        {"OaMem-Adaptive": adaptive_rankings},
        args.k,
    )
    bimem_summary["family"] = "OaMem"
    return pd.concat([mem0_summary, bimem_summary], ignore_index=True)


def build_llm_bundles(base_cases, args) -> list[MethodBundle]:
    bundles: list[MethodBundle] = []

    mem0_memories, mem0_cases = build_mem0_style_store(base_cases, args.llm_cases, args.distractors, args.seed)
    mem0_rankings = rank_mem0_style(mem0_memories, mem0_cases, max(args.k * 4, args.adaptive_budget * 2))

    def mem0_get_context(idx: int):
        return format_mem0_candidates(mem0_memories, mem0_rankings[idx], args.k)

    bundles.append(
        MethodBundle(
            method="Mem0-style Search",
            family="Mem0-style",
            update_cases=mem0_cases,
            candidate_text_by_id={memory.memory_id: memory.memory for memory in mem0_memories},
            get_context=mem0_get_context,
        )
    )

    bimem_memories, bimem_cases = build_type_consistent_atomic_store(
        base_cases, args.llm_cases, args.distractors, args.seed
    )
    limit = min(max(args.k * 4, args.adaptive_budget * 2), len(bimem_memories))
    vector_rankings = vector_rank_structured(bimem_memories, bimem_cases, limit)
    structured_rankings = rank_structured_index(bimem_memories, bimem_cases, limit)
    adaptive_rankings = rank_structured_adaptive(vector_rankings, structured_rankings, bimem_cases, args.adaptive_budget)
    diagnostics_ops = {op.upper() for op in args.candidate_diagnostics_ops}

    def bimem_get_context(idx: int):
        new_memory = bimem_cases[idx].new_memory
        include_diagnostics = infer_operation(new_memory) in diagnostics_ops
        return format_structured_candidates(
            bimem_memories,
            adaptive_rankings[idx],
            args.k,
            args.per_doc_chars,
            new_memory,
            include_diagnostics,
        )

    bundles.append(
        MethodBundle(
            method="OaMem-UpdateDiag",
            family="OaMem",
            update_cases=bimem_cases,
            candidate_text_by_id={memory.memory_id: memory.text for memory in bimem_memories},
            get_context=bimem_get_context,
        )
    )
    return bundles


def run_llm_comparison(base_cases, args):
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set.")
    client = OpenAI(api_key=api_key, base_url=args.api_base)
    judge_model = args.judge_model or args.model
    raw_path = args.output_dir / "mem0_style_llm_raw.jsonl"
    completed: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    if raw_path.exists() and not args.no_resume:
        with raw_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                completed.add((row["case_id"], row["method"]))
                rows.append(row)

    bundles = build_llm_bundles(base_cases, args)
    with raw_path.open("a", encoding="utf-8") as f:
        for bundle in bundles:
            for case_idx, case in enumerate(bundle.update_cases):
                if (case.case_id, bundle.method) in completed:
                    continue
                context, candidate_ids = bundle.get_context(case_idx)
                target_retrieved = None if case.gold_operation == "ADD" else case.gold_target_id in candidate_ids
                started = time.perf_counter()
                try:
                    pred, pred_usage, pred_latency, decision_attempts = decide_update_with_retries(
                        client,
                        args.model,
                        case.new_memory,
                        context,
                        candidate_ids,
                        max_retries=args.decision_retries,
                        add_boundary_guidance=args.add_boundary_guidance,
                    )
                    predicted_operation = extract_operation(pred)
                    raw_predicted_target = extract_target(pred)
                    predicted_target = canonicalize_target_reference(raw_predicted_target, candidate_ids)
                    predicted_operation, predicted_target, postprocess_applied, postprocess_reason = apply_add_prior_guard(
                        case.new_memory,
                        predicted_operation,
                        predicted_target,
                        bundle.candidate_text_by_id if args.add_prior_guard else None,
                    )
                    op_guard_applied = False
                    op_guard_reason = ""
                    if args.operation_prior_guard:
                        predicted_operation, predicted_target, op_guard_applied, op_guard_reason = apply_operation_prior_guard(
                            case.new_memory,
                            predicted_operation,
                            predicted_target,
                            bundle.candidate_text_by_id,
                            candidate_ids,
                        )
                    postprocess_applied = postprocess_applied or op_guard_applied
                    postprocess_reason = ";".join(reason for reason in [postprocess_reason, op_guard_reason] if reason)
                    operation_correct = predicted_operation == case.gold_operation
                    target_correct = exact_target_match(case.gold_operation, case.gold_target_id, predicted_target)
                    normalized_prediction = {
                        "operation": predicted_operation,
                        "target_memory_id": predicted_target,
                        "raw_prediction": pred,
                    }
                    judge, judge_usage, judge_latency = judge_update_operation_target_only(
                        client,
                        judge_model,
                        case,
                        normalized_prediction,
                        "\n".join(candidate_ids),
                    )
                    judge_label = str(judge.get("label", "")).upper()
                    if judge_label not in {"CORRECT", "WRONG"}:
                        judge_label = "WRONG"
                    row = {
                        "case_id": case.case_id,
                        "source_query_id": case.source_query_id,
                        "source_question_type": case.source_question_type,
                        "gold_operation": case.gold_operation,
                        "gold_target_id": case.gold_target_id,
                        "new_memory": case.new_memory,
                        "method": bundle.method,
                        "family": bundle.family,
                        "memory_setting": bundle.family,
                        "retrieved_doc_ids": candidate_ids,
                        "target_retrieved": target_retrieved,
                        "raw_prediction": pred,
                        "predicted_operation": predicted_operation,
                        "raw_predicted_target_id": raw_predicted_target,
                        "predicted_target_id": predicted_target,
                        "prediction_rationale": str(pred.get("rationale", "")),
                        "decision_attempts": decision_attempts,
                        "postprocess_applied": postprocess_applied,
                        "postprocess_reason": postprocess_reason,
                        "operation_correct": operation_correct,
                        "target_correct": target_correct,
                        "judge_label": judge_label,
                        "judge_reason": str(judge.get("reason", "")),
                        "context_tokens": approx_tokens(context),
                        "decision_latency_s": pred_latency,
                        "judge_latency_s": judge_latency,
                        "total_latency_s": pred_latency + judge_latency,
                        **usage_dict(pred_usage, "decision"),
                        **usage_dict(judge_usage, "judge"),
                    }
                    row["api_total_tokens"] = row["decision_total_tokens"] + row["judge_total_tokens"]
                except Exception as exc:
                    row = {
                        "case_id": case.case_id,
                        "source_query_id": case.source_query_id,
                        "source_question_type": case.source_question_type,
                        "gold_operation": case.gold_operation,
                        "gold_target_id": case.gold_target_id,
                        "new_memory": case.new_memory,
                        "method": bundle.method,
                        "family": bundle.family,
                        "memory_setting": bundle.family,
                        "retrieved_doc_ids": candidate_ids,
                        "target_retrieved": target_retrieved,
                        "raw_prediction": {},
                        "predicted_operation": "ERROR",
                        "raw_predicted_target_id": None,
                        "predicted_target_id": None,
                        "prediction_rationale": repr(exc),
                        "decision_attempts": 0,
                        "postprocess_applied": False,
                        "postprocess_reason": "",
                        "operation_correct": False,
                        "target_correct": False,
                        "judge_label": "ERROR",
                        "judge_reason": repr(exc),
                        "context_tokens": approx_tokens(context),
                        "decision_latency_s": 0.0,
                        "judge_latency_s": 0.0,
                        "total_latency_s": time.perf_counter() - started,
                        "decision_prompt_tokens": 0,
                        "decision_completion_tokens": 0,
                        "decision_total_tokens": 0,
                        "judge_prompt_tokens": 0,
                        "judge_completion_tokens": 0,
                        "judge_total_tokens": 0,
                        "api_total_tokens": 0,
                    }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
                print(
                    f"{case.case_id} | {bundle.method} | gold={case.gold_operation} "
                    f"pred={row['predicted_operation']} judge={row['judge_label']} "
                    f"target_retrieved={row['target_retrieved']} tokens={row['api_total_tokens']}"
                )
    valid_rows = [row for row in rows if row.get("judge_label") in {"CORRECT", "WRONG"}]
    return summarize_update_rows(valid_rows), valid_rows


def write_report(path: Path, retrieval_summary: pd.DataFrame, llm_summary: pd.DataFrame, metadata: dict):
    def fmt_table(df: pd.DataFrame) -> str:
        local = df.copy()
        for col in [
            "target_recall",
            "add_candidate_rate",
            "exact_accuracy",
            "judge_accuracy",
            "operation_accuracy",
            "target_accuracy",
            "candidate_recall",
        ]:
            if col in local:
                local[col] = local[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
        for col in ["avg_candidates", "avg_context_tokens", "avg_api_tokens", "avg_latency_s"]:
            if col in local:
                local[col] = local[col].map(lambda x: "" if pd.isna(x) else f"{x:.1f}")
        return local.to_markdown(index=False)

    retrieval_overall = retrieval_summary[retrieval_summary.operation == "overall"].sort_values(
        ["target_recall", "avg_context_tokens"], ascending=[False, True]
    )
    retrieval_update = retrieval_summary[retrieval_summary.operation == "UPDATE"].sort_values(
        ["target_recall", "avg_context_tokens"], ascending=[False, True]
    )
    llm_overall = llm_summary[llm_summary.gold_operation == "overall"].sort_values(
        ["exact_accuracy", "avg_api_tokens"], ascending=[False, True]
    )
    llm_by_op = llm_summary[llm_summary.gold_operation != "overall"].sort_values(
        ["gold_operation", "exact_accuracy"], ascending=[True, False]
    )
    lines = [
        "# Mem0-style Comparison",
        "",
        "This experiment adds a Mem0-style baseline under the same LongMemEval-S-derived update benchmark.",
        "The baseline follows the Mem0-style memory interface at the experimental level: concise atomic memories, categories/entities, fixed top-k multi-signal search, and no OaMem update_keys/status/operation-aware budget.",
        "",
        "## Setup",
        "",
        f"- Retrieval cases: {metadata['retrieval_cases']}",
        f"- LLM judge cases: {metadata['llm_cases']}",
        f"- Distractors: {metadata['distractors']}",
        f"- k: {metadata['k']}",
        f"- Adaptive budget: {metadata['adaptive_budget']}",
        f"- Model/Judge: {metadata['model']}",
        "",
        "## Retrieval Overall",
        "",
        fmt_table(
            retrieval_overall[
                ["family", "method", "cases", "target_recall", "add_candidate_rate", "avg_candidates", "avg_context_tokens"]
            ]
        ),
        "",
        "## Retrieval UPDATE Slice",
        "",
        fmt_table(
            retrieval_update[
                ["family", "method", "cases", "target_recall", "avg_candidates", "avg_context_tokens"]
            ]
        ),
        "",
        "## LLM-as-Judge Overall",
        "",
        fmt_table(
            llm_overall[
                [
                    "method",
                    "cases",
                    "judge_accuracy",
                    "exact_accuracy",
                    "operation_accuracy",
                    "target_accuracy",
                    "candidate_recall",
                    "avg_context_tokens",
                    "avg_api_tokens",
                    "avg_latency_s",
                ]
            ]
        ),
        "",
        "## LLM-as-Judge By Operation",
        "",
        fmt_table(
            llm_by_op[
                [
                    "gold_operation",
                    "method",
                    "cases",
                    "judge_accuracy",
                    "exact_accuracy",
                    "operation_accuracy",
                    "target_accuracy",
                    "candidate_recall",
                    "avg_context_tokens",
                    "avg_api_tokens",
                ]
            ]
        ),
        "",
        "## Notes",
        "",
        "- This is a Mem0-style reproducible baseline, not a managed Mem0 cloud API run.",
        "- It isolates the question: does a Mem0-like atomic search layer suffice for operation-aware update control?",
        "- OaMem differs by adding update_keys, explicit lifecycle status, operation-aware adaptive retrieval, and UPDATE-only candidate diagnostics.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/longmemeval_s_cleaned.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/scratch/mem0_like"))
    parser.add_argument("--retrieval-cases", type=int, default=200)
    parser.add_argument("--llm-cases", type=int, default=80)
    parser.add_argument("--distractors", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--adaptive-budget", type=int, default=8)
    parser.add_argument("--per-doc-chars", type=int, default=900)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--api-base", default="https://api.deepseek.com")
    parser.add_argument("--decision-retries", type=int, default=1)
    parser.add_argument("--candidate-diagnostics-ops", nargs="*", default=["UPDATE"])
    parser.add_argument("--add-boundary-guidance", action="store_true", default=True)
    parser.add_argument("--add-prior-guard", action="store_true", default=True)
    parser.add_argument("--operation-prior-guard", action="store_true", default=True)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-llm", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _raw_docs, base_cases = load_longmemeval(args.data_path, 0, args.doc_char_limit)

    retrieval_summary = build_retrieval_comparison(base_cases, args)
    retrieval_summary.to_csv(args.output_dir / "retrieval.csv", index=False)

    if args.skip_llm:
        llm_summary = pd.DataFrame()
        rows: list[dict[str, Any]] = []
    else:
        llm_summary, rows = run_llm_comparison(base_cases, args)
        llm_summary.to_csv(args.output_dir / "llm.csv", index=False)

    metadata = {
        "retrieval_cases": args.retrieval_cases,
        "llm_cases": args.llm_cases,
        "distractors": args.distractors,
        "seed": args.seed,
        "k": args.k,
        "adaptive_budget": args.adaptive_budget,
        "model": args.model,
        "judge_model": args.judge_model or args.model,
        "operation_prior_guard": args.operation_prior_guard,
        "llm_rows": len(rows),
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not llm_summary.empty:
        write_report(args.output_dir / "report.md", retrieval_summary, llm_summary, metadata)
    print("Retrieval:")
    print(retrieval_summary[retrieval_summary.operation == "overall"].to_string(index=False))
    if not llm_summary.empty:
        print("LLM:")
        print(llm_summary[llm_summary.gold_operation == "overall"].to_string(index=False))
    print(f"Wrote {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer

from data_core import (
    MemoryDoc,
    UpdateCase,
    approx_tokens,
    exact_target_match,
    extract_operation,
    extract_target,
    format_candidates,
    load_longmemeval,
    make_retrieval_rankings,
    summarize_update_rows,
    usage_dict,
)
from structured import (
    StructuredMemory,
    infer_operation,
    make_keywords,
    structured_memory,
    vector_rank_structured,
)
from llm_judge import (
    apply_add_prior_guard,
    canonicalize_target_reference,
    decide_update_with_retries,
    format_structured_candidates,
    judge_update_operation_target_only,
)
from mem0_like import (
    Mem0StyleMemory,
    apply_operation_prior_guard,
    evaluate_retrieval,
    extract_entities,
    infer_categories,
    rrf_fuse,
    top_order,
)
from oamem_core import rank_oamem
from update_cases import (
    build_type_consistent_cases,
    build_type_consistent_raw_store,
)


@dataclass(frozen=True)
class StyleMemory:
    memory_id: str
    text: str
    family: str
    categories: tuple[str, ...]
    entities: tuple[str, ...]
    namespace: str
    ordinal: int


@dataclass(frozen=True)
class MethodBundle:
    method: str
    family: str
    update_cases: list[UpdateCase]
    candidate_text_by_id: dict[str, str]
    get_context: Callable[[int], tuple[str, list[str]]]


STYLE_METHODS = {
    "memgpt": ("MemGPT", "MemGPT"),
    "zep": ("Zep", "Zep"),
    "langmem": ("LangMem", "LangMem"),
}


def namespace_for(question: str, answer: str) -> str:
    categories = infer_categories(question, answer)
    if "relationship" in categories:
        return "profile.relationships"
    if "location" in categories:
        return "profile.locations"
    if "preference" in categories:
        return "profile.preferences"
    if "temporal" in categories:
        return "episodic.timeline"
    if "quantity_fact" in categories:
        return "profile.quantities"
    return "profile.facts"


def make_style_memory(style: str, memory_id: str, question: str, answer: str, ordinal: int) -> StyleMemory:
    categories = infer_categories(question, answer)
    entities = extract_entities(f"{question} {answer}")
    namespace = namespace_for(question, answer)
    if style == "memgpt":
        text = (
            "Archival memory entry.\n"
            f"Personal question: \"{question}\"\n"
            f"Stored answer: \"{answer}\""
        )
    elif style == "zep":
        text = (
            "Temporal entity fact.\n"
            f"Personal question: \"{question}\"\n"
            f"Stored answer: \"{answer}\"\n"
            f"Entities: {', '.join(entities[:12])}\n"
            f"Categories: {', '.join(categories)}"
        )
    elif style == "langmem":
        text = (
            f"Namespace: {namespace}\n"
            f"Personal question: \"{question}\"\n"
            f"Stored answer: \"{answer}\"\n"
            f"Memory type: semantic profile fact"
        )
    else:
        raise ValueError(f"Unknown style: {style}")
    return StyleMemory(
        memory_id=memory_id,
        text=text,
        family=STYLE_METHODS[style][0],
        categories=categories,
        entities=entities,
        namespace=namespace,
        ordinal=ordinal,
    )


def build_mem0_store(base_cases, total_cases: int, distractors: int, seed: int):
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
            memory = Mem0StyleMemory(
                memory_id=target_id,
                memory=(
                    "User memory.\n"
                    f"Personal question: \"{source.question}\"\n"
                    f"Stored answer: \"{source.answer}\"\n"
                    f"Categories: {', '.join(infer_categories(source.question, source.answer))}"
                ),
                categories=infer_categories(source.question, source.answer),
                entities=extract_entities(f"{source.question} {source.answer}"),
            )
            memories.append(memory)
            target_text = memory.memory
        remapped.append(replace(case, gold_target_id=target_id, gold_target_text=target_text))

    distractor_pool = [case for case in base_cases if case.query_id not in selected_source_ids and case.answer]
    order = rng.permutation(len(distractor_pool))
    for ordinal, idx in enumerate(order[:distractors], start=len(memories)):
        case = distractor_pool[int(idx)]
        memories.append(
            Mem0StyleMemory(
                memory_id=f"mem0_distractor_{case.query_id}",
                memory=(
                    "User memory.\n"
                    f"Personal question: \"{case.question}\"\n"
                    f"Stored answer: \"{case.answer}\"\n"
                    f"Categories: {', '.join(infer_categories(case.question, case.answer))}"
                ),
                categories=infer_categories(case.question, case.answer),
                entities=extract_entities(f"{case.question} {case.answer}"),
            )
        )
    rng.shuffle(memories)
    return memories, remapped


def build_style_store(style: str, base_cases, total_cases: int, distractors: int, seed: int):
    cases = build_type_consistent_cases(base_cases, total_cases, seed)
    base_by_id = {case.query_id: case for case in base_cases}
    selected_source_ids = {case.source_query_id for case in cases}
    rng = np.random.default_rng(seed)

    memories: list[StyleMemory] = []
    remapped: list[UpdateCase] = []
    for ordinal, case in enumerate(cases):
        target_id = None
        target_text = None
        if case.gold_operation != "ADD":
            source = base_by_id[case.source_query_id]
            target_id = f"{style}_{case.case_id}"
            memory = make_style_memory(style, target_id, source.question, source.answer, ordinal)
            memories.append(memory)
            target_text = memory.text
        remapped.append(replace(case, gold_target_id=target_id, gold_target_text=target_text))

    distractor_pool = [case for case in base_cases if case.query_id not in selected_source_ids and case.answer]
    order = rng.permutation(len(distractor_pool))
    for offset, idx in enumerate(order[:distractors], start=len(memories)):
        case = distractor_pool[int(idx)]
        memories.append(make_style_memory(style, f"{style}_distractor_{case.query_id}", case.question, case.answer, offset))
    rng.shuffle(memories)
    return memories, remapped


def rank_semantic(texts: list[str], queries: list[str], limit: int) -> list[np.ndarray]:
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
    doc_matrix = vectorizer.fit_transform(texts)
    query_matrix = vectorizer.transform(queries)
    rankings: list[np.ndarray] = []
    for row_idx in range(query_matrix.shape[0]):
        scores = query_matrix.getrow(row_idx) @ doc_matrix.T
        rankings.append(top_order(np.asarray(scores.toarray()).ravel(), min(limit, len(texts))))
    return rankings


def format_mem0_paper_candidates(memories: list[Mem0StyleMemory], ranking: np.ndarray, k: int):
    pieces: list[str] = []
    ids: list[str] = []
    for rank, idx in enumerate(ranking[:k], start=1):
        memory = memories[int(idx)]
        ids.append(memory.memory_id)
        pieces.append(f"[{rank}] memory_id={memory.memory_id}\n{memory.memory}")
    return "\n\n".join(pieces), ids


def rank_style_memories(style: str, memories: list[StyleMemory], update_cases: list[UpdateCase], limit: int):
    memory_texts = [memory.text for memory in memories]
    query_texts = [case.new_memory for case in update_cases]
    semantic_rankings = rank_semantic(memory_texts, query_texts, limit)
    if style == "memgpt":
        return semantic_rankings

    memory_keywords = [set(make_keywords(memory.text, max_terms=24)) for memory in memories]
    memory_entities = [set(memory.entities) for memory in memories]
    memory_categories = [set(memory.categories) for memory in memories]
    memory_namespaces = [memory.namespace for memory in memories]
    keyword_rankings: list[np.ndarray] = []
    entity_rankings: list[np.ndarray] = []
    namespace_rankings: list[np.ndarray] = []

    for case in update_cases:
        query_keywords = set(make_keywords(case.new_memory, max_terms=24))
        query_entities = set(extract_entities(case.new_memory))
        query_categories = set(infer_categories(case.question, case.gold_answer))
        query_namespace = namespace_for(case.question, case.gold_answer)
        keyword_scores = np.zeros(len(memories), dtype=np.float32)
        entity_scores = np.zeros(len(memories), dtype=np.float32)
        namespace_scores = np.zeros(len(memories), dtype=np.float32)
        for idx, memory in enumerate(memories):
            keyword_scores[idx] = len(query_keywords & memory_keywords[idx]) + 0.3 * len(
                query_categories & memory_categories[idx]
            )
            entity_scores[idx] = len(query_entities & memory_entities[idx])
            namespace_scores[idx] = (1.0 if memory_namespaces[idx] == query_namespace else 0.0) + 0.25 * len(
                query_categories & memory_categories[idx]
            )
            if style == "zep":
                entity_scores[idx] += max(0.0, 0.15 - 0.00002 * memory.ordinal)
        keyword_rankings.append(top_order(keyword_scores, min(limit, len(memories))))
        entity_rankings.append(top_order(entity_scores, min(limit, len(memories))))
        namespace_rankings.append(top_order(namespace_scores, min(limit, len(memories))))

    if style == "zep":
        return rrf_fuse([semantic_rankings, entity_rankings, keyword_rankings], min(limit, len(memories)))
    if style == "langmem":
        return rrf_fuse([namespace_rankings, semantic_rankings, keyword_rankings], min(limit, len(memories)))
    raise ValueError(f"Unknown style: {style}")


def format_style_candidates(memories: list[StyleMemory], ranking: np.ndarray, k: int):
    pieces: list[str] = []
    ids: list[str] = []
    for rank, idx in enumerate(ranking[:k], start=1):
        memory = memories[int(idx)]
        ids.append(memory.memory_id)
        pieces.append(
            f"[{rank}] memory_id={memory.memory_id}\n"
            f"family={memory.family}\n"
            f"namespace={memory.namespace}\n"
            f"categories={', '.join(memory.categories)}\n"
            f"entities={', '.join(memory.entities[:12])}\n"
            f"{memory.text}"
        )
    return "\n\n".join(pieces), ids


def build_oamem_store(base_cases, total_cases: int, distractors: int, seed: int):
    cases = build_type_consistent_cases(base_cases, total_cases, seed)
    base_by_id = {case.query_id: case for case in base_cases}
    selected_source_ids = {case.source_query_id for case in cases}
    rng = np.random.default_rng(seed)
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

    distractor_pool = [case for case in base_cases if case.query_id not in selected_source_ids and case.answer]
    order = rng.permutation(len(distractor_pool))
    for idx in order[:distractors]:
        case = distractor_pool[int(idx)]
        memories.append(structured_memory(f"oamem_distractor_{case.query_id}", case.question, case.answer))
    rng.shuffle(memories)
    return memories, remapped


def build_raw_bundle(raw_docs: list[MemoryDoc], base_cases, total_cases: int, distractors: int, seed: int, args):
    raw_memory_docs, raw_update_cases = build_type_consistent_raw_store(raw_docs, base_cases, total_cases, distractors, seed)
    rankings_by_method = make_retrieval_rankings(raw_memory_docs, raw_update_cases, args)
    rankings = rankings_by_method["Index+Vector/Union"]

    def get_context(idx: int):
        return format_candidates(raw_memory_docs, rankings[idx], args.k, args.per_doc_chars)

    return MethodBundle(
        method="Raw RAG",
        family="Raw RAG",
        update_cases=raw_update_cases,
        candidate_text_by_id={doc.doc_id: doc.text for doc in raw_memory_docs},
        get_context=get_context,
    ), raw_memory_docs, raw_update_cases, rankings


def build_method_bundle(kind: str, raw_docs, base_cases, total_cases: int, distractors: int, seed: int, args):
    if kind == "raw":
        bundle, memory_docs, cases, rankings = build_raw_bundle(raw_docs, base_cases, total_cases, distractors, seed, args)
        memory_ids = [doc.doc_id for doc in memory_docs]
        memory_texts = [doc.text for doc in memory_docs]
        return bundle, memory_ids, memory_texts, cases, rankings

    limit = max(args.k * 4, args.adaptive_budget * 2)
    if kind == "mem0":
        memories, cases = build_mem0_store(base_cases, total_cases, distractors, seed)
        rankings = rank_semantic(
            [memory.memory for memory in memories],
            [case.new_memory for case in cases],
            min(limit, len(memories)),
        )

        def get_context(idx: int):
            return format_mem0_paper_candidates(memories, rankings[idx], args.k)

        bundle = MethodBundle(
            method="Mem0",
            family="Mem0",
            update_cases=cases,
            candidate_text_by_id={memory.memory_id: memory.memory for memory in memories},
            get_context=get_context,
        )
        return bundle, [memory.memory_id for memory in memories], [memory.memory for memory in memories], cases, rankings

    if kind in STYLE_METHODS:
        memories, cases = build_style_store(kind, base_cases, total_cases, distractors, seed)
        rankings = rank_style_memories(kind, memories, cases, min(limit, len(memories)))

        def get_context(idx: int):
            return format_style_candidates(memories, rankings[idx], args.k)

        bundle = MethodBundle(
            method=STYLE_METHODS[kind][1],
            family=STYLE_METHODS[kind][0],
            update_cases=cases,
            candidate_text_by_id={memory.memory_id: memory.text for memory in memories},
            get_context=get_context,
        )
        return bundle, [memory.memory_id for memory in memories], [memory.text for memory in memories], cases, rankings

    if kind == "oamem":
        memories, cases = build_oamem_store(base_cases, total_cases, distractors, seed)
        local_limit = min(limit, len(memories))
        vector_rankings = vector_rank_structured(memories, cases, local_limit)
        rankings = rank_oamem(
            memories,
            cases,
            vector_rankings,
            local_limit,
            max_candidates=args.adaptive_budget,
        )
        diagnostics_ops = {op.upper() for op in args.candidate_diagnostics_ops}

        def get_context(idx: int):
            new_memory = cases[idx].new_memory
            include_diagnostics = infer_operation(new_memory) in diagnostics_ops
            return format_structured_candidates(
                memories,
                rankings[idx],
                args.k,
                args.per_doc_chars,
                new_memory,
                include_diagnostics,
            )

        bundle = MethodBundle(
            method="OaMem",
            family="OaMem",
            update_cases=cases,
            candidate_text_by_id={memory.memory_id: memory.text for memory in memories},
            get_context=get_context,
        )
        return bundle, [memory.memory_id for memory in memories], [memory.text for memory in memories], cases, rankings

    raise ValueError(f"Unknown method kind: {kind}")


def family_summary(summary: pd.DataFrame, bundles: list[MethodBundle]) -> pd.DataFrame:
    if summary.empty:
        return summary
    family_by_method = {bundle.method: bundle.family for bundle in bundles}
    summary = summary.copy()
    summary.insert(0, "family", summary["method"].map(family_by_method))
    return summary


def run_retrieval(raw_docs, base_cases, args) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for kind in args.methods:
        _bundle, memory_ids, memory_texts, cases, rankings = build_method_bundle(
            kind,
            raw_docs,
            base_cases,
            args.retrieval_cases,
            args.distractors,
            args.seed,
            args,
        )
        frame = evaluate_retrieval(memory_ids, memory_texts, cases, {_bundle.method: rankings}, args.k)
        frame.insert(0, "family", _bundle.family)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_completed(path: Path) -> set[tuple[str, str]]:
    completed: set[tuple[str, str]] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            completed.add((row["case_id"], row["method"]))
    return completed


def run_llm(raw_docs, base_cases, args):
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set.")
    client = OpenAI(api_key=api_key, base_url=args.api_base)
    judge_model = args.judge_model or args.model
    method_kinds = args.llm_methods or args.methods
    bundles = [
        build_method_bundle(kind, raw_docs, base_cases, args.llm_cases, args.distractors, args.seed, args)[0]
        for kind in method_kinds
    ]

    raw_path = args.output_dir / "formal_update_llm_raw.jsonl"
    completed = set() if args.no_resume else load_completed(raw_path)
    rows: list[dict[str, Any]] = []
    if raw_path.exists() and not args.no_resume:
        with raw_path.open("r", encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())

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
    return family_summary(summarize_update_rows(valid_rows), bundles), valid_rows


def fmt_table(df: pd.DataFrame) -> str:
    local = df.copy()
    for col in [
        "target_recall",
        "add_candidate_rate",
        "judge_accuracy",
        "exact_accuracy",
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


def write_report(path: Path, retrieval_summary: pd.DataFrame, llm_summary: pd.DataFrame, metadata: dict[str, Any]):
    retrieval_overall = retrieval_summary[retrieval_summary.operation == "overall"].sort_values(
        ["target_recall", "avg_context_tokens"], ascending=[False, True]
    )
    retrieval_update = retrieval_summary[retrieval_summary.operation == "UPDATE"].sort_values(
        ["target_recall", "avg_context_tokens"], ascending=[False, True]
    )
    lines = [
        "# Formal OaMem Comparison",
        "",
        "This is the formal 200-case LongMemEval-S-derived update benchmark.",
        "Baselines use short paper-facing names; Mem0 follows the paper-aligned atomic semantic top-k setting.",
        "",
        "## Setup",
        "",
        f"- Retrieval cases: {metadata['retrieval_cases']}",
        f"- LLM cases: {metadata['llm_cases']}",
        f"- Distractors: {metadata['distractors']}",
        f"- k: {metadata['k']}",
        f"- OaMem architecture: semantic backbone + update-key slot reranking + ADD suppression + status filtering",
        f"- OaMem final budget: {metadata['adaptive_budget']}",
        f"- Model/Judge: {metadata['model']} / {metadata['judge_model']}",
        "",
        "## Retrieval Leaderboard",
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
    ]
    if not llm_summary.empty:
        llm_overall = llm_summary[llm_summary.gold_operation == "overall"].sort_values(
            ["exact_accuracy", "avg_api_tokens"], ascending=[False, True]
        )
        llm_by_op = llm_summary[llm_summary.gold_operation != "overall"].sort_values(
            ["gold_operation", "exact_accuracy"], ascending=[True, False]
        )
        lines.extend(
            [
                "",
                "## Operation Decision Leaderboard",
                "",
                fmt_table(
                    llm_overall[
                        [
                            "family",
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
                "## Operation Decision By Operation",
                "",
                fmt_table(
                    llm_by_op[
                        [
                            "gold_operation",
                            "family",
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
            ]
        )
    lines.extend(
        [
            "",
            "## Reading Notes",
            "",
            "- `target_recall` and `candidate_recall` are defined for UPDATE / DELETE / NOOP; ADD has no old target.",
            "- OaMem should be read as an operation-aware update-control layer over atomic memory, not as a claim that other systems lack memory operations.",
            "- MemGPT, Zep, and LangMem are mechanism-level approximations, not managed service runs.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/longmemeval_s_cleaned.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/scratch/baselines"))
    parser.add_argument("--retrieval-cases", type=int, default=200)
    parser.add_argument("--llm-cases", type=int, default=200)
    parser.add_argument("--distractors", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--adaptive-budget", type=int, default=8)
    parser.add_argument("--per-doc-chars", type=int, default=900)
    parser.add_argument("--tfidf-max-features", type=int, default=80_000)
    parser.add_argument("--keywords-per-doc", type=int, default=35)
    parser.add_argument("--query-terms", type=int, default=16)
    parser.add_argument("--keyword-weight", type=float, default=1.0)
    parser.add_argument("--tag-weight", type=float, default=0.18)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--api-base", default="https://api.deepseek.com")
    parser.add_argument("--methods", nargs="+", default=["raw", "mem0", "memgpt", "zep", "langmem", "oamem"])
    parser.add_argument("--llm-methods", nargs="*", default=[])
    parser.add_argument("--decision-retries", type=int, default=1)
    parser.add_argument("--candidate-diagnostics-ops", nargs="*", default=["UPDATE"])
    parser.add_argument("--add-boundary-guidance", action="store_true", default=True)
    parser.add_argument("--add-prior-guard", action="store_true", default=True)
    parser.add_argument("--operation-prior-guard", action="store_true", default=True)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_docs, base_cases = load_longmemeval(args.data_path, 0, args.doc_char_limit)

    retrieval_summary = run_retrieval(raw_docs, base_cases, args)
    retrieval_summary.to_csv(args.output_dir / "formal_update_retrieval_summary.csv", index=False)

    if args.skip_llm:
        llm_summary = pd.DataFrame()
        rows: list[dict[str, Any]] = []
    else:
        llm_summary, rows = run_llm(raw_docs, base_cases, args)
        llm_summary.to_csv(args.output_dir / "formal_update_llm_summary.csv", index=False)

    metadata = {
        "retrieval_cases": args.retrieval_cases,
        "llm_cases": args.llm_cases,
        "distractors": args.distractors,
        "seed": args.seed,
        "k": args.k,
        "adaptive_budget": args.adaptive_budget,
        "oamem_architecture": "semantic_backbone+update_key_slot_rerank+operation_boundary+status_filter",
        "methods": args.methods,
        "llm_methods": args.llm_methods or args.methods,
        "model": args.model,
        "judge_model": args.judge_model or args.model,
        "llm_rows": len(rows),
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(args.output_dir / "formal_update_report.md", retrieval_summary, llm_summary, metadata)
    print("Retrieval overall:")
    print(retrieval_summary[retrieval_summary.operation == "overall"].to_string(index=False))
    if not llm_summary.empty:
        print("LLM overall:")
        print(llm_summary[llm_summary.gold_operation == "overall"].to_string(index=False))
    print(f"Wrote {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

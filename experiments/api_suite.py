from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from openai import OpenAI

from data_core import (
    MemoryDoc,
    QueryCase,
    UpdateCase,
    approx_tokens,
    chat_json,
    exact_target_match,
    extract_operation,
    extract_target,
    format_candidates,
    load_longmemeval,
    make_retrieval_rankings,
    summarize_update_rows,
    usage_dict,
)
from baselines import rank_semantic, rank_style_memories
from natural_update_suite import VARIANTS, apply_query_variant
from reporting import fmt_table
from structured import StructuredMemory, extract_personal_question, infer_operation, tokenize, vector_rank_structured
from llm_judge import (
    canonicalize_target_reference,
    decide_update_with_retries,
    judge_update_operation_target_only,
    normalize_question_text,
    sum_usages,
)
from stress import (
    build_cases,
    build_distractor_pairs,
    build_mem0_store,
    build_oamem_store,
    build_style_store,
    make_raw_args,
)
from oamem_core import rank_oamem
from update_cases import build_type_consistent_raw_store


@dataclass(frozen=True)
class MethodBundle:
    method: str
    query_variant: str
    update_cases: list[UpdateCase]
    candidate_text_by_id: dict[str, str]
    get_context: Callable[[int], tuple[str, list[str]]]


def parse_methods(raw: str) -> list[str]:
    methods = [item.strip() for item in raw.split(",") if item.strip()]
    valid = {"Raw RAG", "Mem0", "MemGPT", "Zep", "LangMem", "OaMem"}
    unknown = [method for method in methods if method not in valid]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    return methods


def parse_operations(raw: str) -> tuple[str, ...]:
    operations = tuple(item.strip().upper() for item in raw.split(",") if item.strip())
    valid = {"ADD", "UPDATE", "DELETE", "NOOP"}
    unknown = [operation for operation in operations if operation not in valid]
    if unknown:
        raise ValueError(f"Unknown operations: {unknown}")
    return operations


def operation_allowed(args: argparse.Namespace, case: UpdateCase) -> bool:
    return not args.operation_filter or case.gold_operation in args.operation_filter


CUE_RE = re.compile(r"Topic cue:\s*([^.]*)\.", re.IGNORECASE)
GENERIC_CUE_TERMS = {
    "detail",
    "education",
    "location",
    "personal",
    "preference",
    "quantity",
    "relationship",
    "timeline",
}


def format_mem0_candidates(memories, ranking: np.ndarray, k: int, per_doc_chars: int) -> tuple[str, list[str]]:
    pieces: list[str] = []
    ids: list[str] = []
    for rank, idx in enumerate(ranking[:k], start=1):
        memory = memories[int(idx)]
        ids.append(memory.memory_id)
        text = memory.memory[:per_doc_chars]
        pieces.append(f"[{rank}] memory_id={memory.memory_id}\n{text}")
    return "\n\n".join(pieces), ids


def format_style_candidates(memories, ranking: np.ndarray, k: int, per_doc_chars: int) -> tuple[str, list[str]]:
    pieces: list[str] = []
    ids: list[str] = []
    for rank, idx in enumerate(ranking[:k], start=1):
        memory = memories[int(idx)]
        ids.append(memory.memory_id)
        text = memory.text[:per_doc_chars]
        pieces.append(f"[{rank}] memory_id={memory.memory_id}\n{text}")
    return "\n\n".join(pieces), ids


def format_oamem_candidates(
    memories: list[StructuredMemory],
    ranking: np.ndarray,
    k: int,
    per_doc_chars: int,
    new_memory: str,
) -> tuple[str, list[str]]:
    pieces: list[str] = []
    ids: list[str] = []
    raw_query_question = extract_personal_question(new_memory)
    has_explicit_question = raw_query_question != new_memory
    query_question = normalize_question_text(raw_query_question) if has_explicit_question else ""
    slot_diagnostics = getattr(format_oamem_candidates, "slot_diagnostics", False)
    for rank, idx in enumerate(ranking[:k], start=1):
        memory = memories[int(idx)]
        ids.append(memory.memory_id)
        text = memory.text[:per_doc_chars]
        keys = ", ".join(key for key in memory.update_keys[:10] if key.startswith(("question:", "slot:")))
        slot_match = "unknown"
        if slot_diagnostics:
            memory_question = normalize_question_text(extract_personal_question(memory.text))
            if not query_question:
                slot_match = "unavailable"
            else:
                slot_match = "exact_question" if query_question == memory_question else "not_exact_question"
        pieces.append(
            f"[{rank}] memory_id={memory.memory_id}\n"
            + f"status={memory.status}\n"
            + (f"slot_match={slot_match}\n" if slot_diagnostics else "")
            + f"update_keys={keys}\n"
            + f"{text}"
        )
    context = "\n\n".join(pieces)
    if slot_diagnostics and query_question and context:
        context = (
            "Operation-aware note: for UPDATE/DELETE/NOOP, prefer a candidate with "
            "slot_match=exact_question. Do not choose a candidate merely because its stored "
            "answer text resembles the new answer. If the new memory says updated/corrected "
            "or current answer should now be, choose UPDATE for the exact-question candidate "
            "instead of NOOP on a different answer-similar candidate.\n\n"
            + context
        )
    return context, ids


def build_method_bundles(
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    args: argparse.Namespace,
) -> list[MethodBundle]:
    max_limit = max(args.k * 4, args.adaptive_budget * 2)
    cases = build_cases(base_cases, args.cases, args.seed)
    base_by_id = {case.query_id: case for case in base_cases}
    selected_source_ids = {case.source_query_id for case in cases}
    distractors = build_distractor_pairs(raw_docs, base_cases, selected_source_ids, args.distractors, args.seed + 19)

    bundles: list[MethodBundle] = []

    if "Raw RAG" in args.methods:
        raw_store, raw_cases = build_type_consistent_raw_store(raw_docs, base_cases, args.cases, args.distractors, args.seed)
        raw_cases = apply_query_variant(raw_cases, args.query_variant)
        raw_rankings = make_retrieval_rankings(raw_store, raw_cases, make_raw_args(args, args.k))["Vector-only/TFIDF"]

        def raw_context(idx: int) -> tuple[str, list[str]]:
            return format_candidates(raw_store, raw_rankings[idx], args.k, args.per_doc_chars)

        bundles.append(
            MethodBundle(
                method="Raw RAG",
                query_variant=args.query_variant,
                update_cases=raw_cases,
                candidate_text_by_id={doc.doc_id: doc.text for doc in raw_store},
                get_context=raw_context,
            )
        )

    if "Mem0" in args.methods:
        mem0_memories, mem0_cases = build_mem0_store(cases, base_by_id, distractors, args.seed)
        mem0_cases = apply_query_variant(mem0_cases, args.query_variant)
        mem0_rankings = rank_semantic(
            [memory.memory for memory in mem0_memories],
            [case.new_memory for case in mem0_cases],
            min(max_limit, len(mem0_memories)),
        )

        def mem0_context(idx: int) -> tuple[str, list[str]]:
            return format_mem0_candidates(mem0_memories, mem0_rankings[idx], args.k, args.per_doc_chars)

        bundles.append(
            MethodBundle(
                method="Mem0",
                query_variant=args.query_variant,
                update_cases=mem0_cases,
                candidate_text_by_id={memory.memory_id: memory.memory for memory in mem0_memories},
                get_context=mem0_context,
            )
        )

    for style, method in [("memgpt", "MemGPT"), ("zep", "Zep"), ("langmem", "LangMem")]:
        if method not in args.methods:
            continue
        memories, style_cases = build_style_store(style, cases, base_by_id, distractors, args.seed)
        style_cases = apply_query_variant(style_cases, args.query_variant)
        rankings = rank_style_memories(style, memories, style_cases, min(max_limit, len(memories)))

        def style_context(idx: int, memories=memories, rankings=rankings) -> tuple[str, list[str]]:
            return format_style_candidates(memories, rankings[idx], args.k, args.per_doc_chars)

        bundles.append(
            MethodBundle(
                method=method,
                query_variant=args.query_variant,
                update_cases=style_cases,
                candidate_text_by_id={memory.memory_id: memory.text for memory in memories},
                get_context=style_context,
            )
        )

    if "OaMem" in args.methods:
        memories, oamem_cases = build_oamem_store(cases, base_by_id, distractors, args.seed)
        oamem_cases = apply_query_variant(oamem_cases, args.query_variant)
        local_limit = min(max_limit, len(memories))
        semantic = vector_rank_structured(memories, oamem_cases, local_limit)
        oamem_rankings = rank_oamem(
            memories,
            oamem_cases,
            semantic,
            local_limit,
            max_candidates=args.adaptive_budget,
        )

        def oamem_context(idx: int) -> tuple[str, list[str]]:
            format_oamem_candidates.slot_diagnostics = args.oamem_slot_diagnostics
            return format_oamem_candidates(
                memories,
                oamem_rankings[idx],
                args.k,
                args.per_doc_chars,
                oamem_cases[idx].new_memory,
            )

        bundles.append(
            MethodBundle(
                method="OaMem",
                query_variant=args.query_variant,
                update_cases=oamem_cases,
                candidate_text_by_id={memory.memory_id: memory.text for memory in memories},
                get_context=oamem_context,
            )
        )

    return bundles


def load_completed(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    completed: set[tuple[str, str, str]] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("judge_label") in {"CORRECT", "WRONG"}:
                completed.add((row["case_id"], row["method"], row.get("query_variant", "exact_question")))
    return completed


def api_retry_delay(exc: Exception, attempt: int, base_delay: float) -> float:
    text = repr(exc).lower()
    if "503" in text or "service_unavailable" in text or "busy" in text:
        return base_delay * (2 ** attempt)
    if "timeout" in text or "timed out" in text:
        return base_delay * (1.5 ** attempt)
    return min(base_delay, 3.0) * (attempt + 1)


def find_exact_question_target(
    new_memory: str,
    candidate_ids: list[str],
    candidate_text_by_id: dict[str, str],
    top_n: int,
) -> tuple[str | None, str]:
    query_question = normalize_question_text(extract_personal_question(new_memory))
    if not query_question:
        return None, "no_query_question"
    for rank, memory_id in enumerate(candidate_ids[:top_n], start=1):
        memory_text = candidate_text_by_id.get(memory_id, "")
        memory_question = normalize_question_text(extract_personal_question(memory_text))
        if memory_question == query_question:
            return memory_id, f"exact_question_rank_{rank}"
    return None, "no_exact_question_candidate"


def topic_cue_terms(new_memory: str) -> set[str]:
    match = CUE_RE.search(new_memory)
    if match:
        source = match.group(1)
    else:
        source = extract_personal_question(new_memory)
    return {term for term in tokenize(source) if term not in GENERIC_CUE_TERMS}


def find_slot_target(
    new_memory: str,
    candidate_ids: list[str],
    candidate_text_by_id: dict[str, str],
    top_n: int,
) -> tuple[str | None, str]:
    exact_target, exact_reason = find_exact_question_target(new_memory, candidate_ids, candidate_text_by_id, top_n)
    if exact_target:
        return exact_target, exact_reason

    cue_terms = topic_cue_terms(new_memory)
    if not cue_terms:
        return None, "no_topic_cue_terms"
    threshold = min(2, len(cue_terms))
    best: tuple[int, int, str] | None = None
    for rank, memory_id in enumerate(candidate_ids[:top_n], start=1):
        memory_text = candidate_text_by_id.get(memory_id, "")
        question_terms = set(tokenize(extract_personal_question(memory_text)))
        score = len(cue_terms & question_terms)
        if best is None or score > best[0]:
            best = (score, rank, memory_id)
    if best and best[0] >= threshold:
        return best[2], f"topic_cue_overlap_{best[0]}_rank_{best[1]}"
    return None, f"weak_topic_cue_overlap_{best[0] if best else 0}"


def format_verifier_candidates(
    candidate_ids: list[str],
    candidate_text_by_id: dict[str, str],
    top_n: int,
    per_doc_chars: int,
) -> str:
    pieces: list[str] = []
    for rank, memory_id in enumerate(candidate_ids[:top_n], start=1):
        text = candidate_text_by_id.get(memory_id, "")[:per_doc_chars]
        pieces.append(f"[{rank}] memory_id={memory_id}\n{text}")
    return "\n\n".join(pieces)


def verify_update_slot(
    client: OpenAI,
    model: str,
    new_memory: str,
    candidates: str,
):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a fact-slot verifier for a long-term memory controller. "
                "The new memory has explicit update/correction intent. "
                "Your job is to decide whether one retrieved candidate is the old memory "
                "for the same personal question or fact slot. Compare the question/fact slot, "
                "not the old answer value. If a candidate has the same question/fact slot, "
                "return operation=UPDATE and copy its memory_id exactly. If no candidate has "
                "the same slot, return operation=ADD and target_memory_id=null. "
                "Return JSON only with keys: operation, target_memory_id, same_slot, rationale."
            ),
        },
        {
            "role": "user",
            "content": (
                "# New updated memory\n"
                f"{new_memory}\n\n"
                "# Candidate old memories\n"
                f"{candidates or 'No candidates retrieved.'}\n\n"
                "Return compact JSON."
            ),
        },
    ]
    return chat_json(client, model, messages, temperature=0.0, max_tokens=260)


def decide_update_with_policy(
    client: OpenAI,
    model: str,
    case: UpdateCase,
    bundle: MethodBundle,
    context: str,
    candidate_ids: list[str],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], Any, float, int, bool, str]:
    if (
        args.decision_policy == "update-slot-lock"
        and bundle.method == "OaMem"
        and infer_operation(case.new_memory) == "UPDATE"
    ):
        target, reason = find_slot_target(
            case.new_memory,
            candidate_ids,
            bundle.candidate_text_by_id,
            args.update_lock_top_n,
        )
        if target:
            return (
                {
                    "operation": "UPDATE",
                    "target_memory_id": target,
                    "rationale": "update intent with exact fact slot",
                    "policy_reason": reason,
                },
                sum_usages([]),
                0.0,
                0,
                True,
                reason,
            )

    prediction, usage, latency, attempts = decide_update_with_retries(
        client,
        model,
        case.new_memory,
        context,
        candidate_ids,
        max_retries=args.decision_retries,
        add_boundary_guidance=args.add_boundary_guidance,
    )

    if (
        args.decision_policy != "update-slot-verify"
        or bundle.method != "OaMem"
        or infer_operation(case.new_memory) != "UPDATE"
    ):
        return prediction, usage, latency, attempts, False, ""

    exact_target, exact_reason = find_slot_target(
        case.new_memory,
        candidate_ids,
        bundle.candidate_text_by_id,
        args.update_verifier_top_n,
    )
    current_operation = extract_operation(prediction)
    current_target = canonicalize_target_reference(extract_target(prediction), candidate_ids)
    if current_operation == "UPDATE" and exact_target and current_target == exact_target:
        return prediction, usage, latency, attempts, False, "standard_already_exact_slot"

    verifier_context = format_verifier_candidates(
        candidate_ids,
        bundle.candidate_text_by_id,
        args.update_verifier_top_n,
        args.per_doc_chars,
    )
    verifier_pred, verifier_usage, verifier_latency = verify_update_slot(
        client,
        model,
        case.new_memory,
        verifier_context,
    )
    verifier_operation = extract_operation(verifier_pred)
    verifier_target = canonicalize_target_reference(extract_target(verifier_pred), candidate_ids)
    if verifier_operation in {"ADD", "UPDATE"}:
        verifier_pred = {
            **verifier_pred,
            "operation": verifier_operation,
            "target_memory_id": verifier_target if verifier_operation == "UPDATE" else None,
            "initial_prediction": prediction,
            "policy_reason": f"verifier_override:{exact_reason}",
        }
        return (
            verifier_pred,
            sum_usages([usage, verifier_usage]),
            latency + verifier_latency,
            attempts + 1,
            True,
            f"verifier_override:{exact_reason}",
        )

    return prediction, sum_usages([usage, verifier_usage]), latency + verifier_latency, attempts + 1, False, "verifier_invalid"


def run_one_case(
    bundle: MethodBundle,
    case_idx: int,
    case: UpdateCase,
    args: argparse.Namespace,
    api_key: str,
    judge_model: str,
) -> dict[str, Any]:
    context, candidate_ids = bundle.get_context(case_idx)
    target_retrieved = None if case.gold_operation == "ADD" else case.gold_target_id in candidate_ids
    last_exc: Exception | None = None
    for attempt in range(args.api_retries + 1):
        try:
            client = OpenAI(api_key=api_key, base_url=args.api_base, timeout=args.api_timeout, max_retries=0)
            (
                pred,
                pred_usage,
                pred_latency,
                decision_attempts,
                policy_applied,
                policy_reason,
            ) = decide_update_with_policy(
                client,
                args.model,
                case,
                bundle,
                context,
                candidate_ids,
                args,
            )
            predicted_operation = extract_operation(pred)
            raw_target = extract_target(pred)
            predicted_target = canonicalize_target_reference(raw_target, candidate_ids)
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
                "query_variant": bundle.query_variant,
                "source_query_id": case.source_query_id,
                "source_question_type": case.source_question_type,
                "gold_operation": case.gold_operation,
                "gold_target_id": case.gold_target_id,
                "new_memory": case.new_memory,
                "method": bundle.method,
                "retrieved_doc_ids": candidate_ids,
                "target_retrieved": target_retrieved,
                "raw_prediction": pred,
                "predicted_operation": predicted_operation,
                "raw_predicted_target_id": raw_target,
                "predicted_target_id": predicted_target,
                "prediction_rationale": str(pred.get("rationale", "")),
                "decision_attempts": decision_attempts,
                "decision_policy": args.decision_policy,
                "policy_applied": policy_applied,
                "policy_reason": policy_reason,
                "api_exception_retries": attempt,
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
            return row
        except Exception as exc:
            last_exc = exc
            if attempt < args.api_retries:
                delay = api_retry_delay(exc, attempt, args.api_retry_base_delay)
                print(
                    f"retrying {case.case_id} | {bundle.method} | attempt={attempt + 1}/{args.api_retries} "
                    f"after {delay:.1f}s | error={type(exc).__name__}",
                    flush=True,
                )
                time.sleep(delay)

    return {
        "case_id": case.case_id,
        "query_variant": bundle.query_variant,
        "source_query_id": case.source_query_id,
        "source_question_type": case.source_question_type,
        "gold_operation": case.gold_operation,
        "gold_target_id": case.gold_target_id,
        "new_memory": case.new_memory,
        "method": bundle.method,
        "retrieved_doc_ids": candidate_ids,
        "target_retrieved": target_retrieved,
        "raw_prediction": {},
        "predicted_operation": "ERROR",
        "raw_predicted_target_id": None,
        "predicted_target_id": None,
        "prediction_rationale": repr(last_exc),
        "decision_attempts": 0,
        "decision_policy": args.decision_policy,
        "policy_applied": False,
        "policy_reason": "",
        "api_exception_retries": args.api_retries,
        "operation_correct": False,
        "target_correct": False,
        "judge_label": "ERROR",
        "judge_reason": repr(last_exc),
        "context_tokens": approx_tokens(context),
        "decision_latency_s": 0.0,
        "judge_latency_s": 0.0,
        "total_latency_s": 0.0,
        "decision_prompt_tokens": 0,
        "decision_completion_tokens": 0,
        "decision_total_tokens": 0,
        "judge_prompt_tokens": 0,
        "judge_completion_tokens": 0,
        "judge_total_tokens": 0,
        "api_total_tokens": 0,
    }


def write_report(path: Path, summary: pd.DataFrame, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    overall = summary[summary.gold_operation == "overall"].sort_values(
        ["exact_accuracy", "judge_accuracy", "avg_api_tokens"],
        ascending=[False, False, True],
    )
    by_operation = summary[summary.gold_operation != "overall"].sort_values(
        ["gold_operation", "exact_accuracy", "judge_accuracy"],
        ascending=[True, False, False],
    )
    raw = pd.DataFrame(rows)
    errors = raw[raw.judge_label.eq("ERROR")] if not raw.empty else pd.DataFrame()

    lines = [
        "# Final API Results",
        "",
        "This is the formal LLM-as-Judge update-decision experiment.",
        "",
        "## Setup",
        "",
        f"- Cases per method: {metadata['cases']}",
        f"- Methods: {', '.join(metadata['methods'])}",
        f"- Query variant: {metadata['query_variant']}",
        f"- Operation filter: {', '.join(metadata.get('operation_filter', [])) or 'none'}",
        f"- Distractors: {metadata['distractors']}",
        f"- k: {metadata['k']}",
        "- OaMem architecture: semantic backbone + update-key slot reranking + ADD suppression + status filtering",
        f"- OaMem final budget: {metadata['adaptive_budget']}",
        f"- Model: {metadata['model']}",
        f"- Judge model: {metadata['judge_model']}",
        f"- Decision retries: {metadata['decision_retries']}",
        f"- Decision policy: {metadata.get('decision_policy', 'standard')}",
        f"- UPDATE verifier top-n: {metadata.get('update_verifier_top_n', 0)}",
        f"- UPDATE lock top-n: {metadata.get('update_lock_top_n', 0)}",
        f"- ADD boundary guidance: {metadata['add_boundary_guidance']}",
        "",
        "## Overall",
        "",
        fmt_table(
            overall,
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
            ],
        ),
        "",
        "## By Operation",
        "",
        fmt_table(
            by_operation,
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
            ],
        ),
    ]
    if not errors.empty:
        lines.extend(["", "## Errors", "", f"- Error rows: {len(errors)}"])
    if not raw.empty and {"decision_policy", "policy_applied"}.issubset(raw.columns):
        policy_summary = (
            raw[raw["judge_label"].isin(["CORRECT", "WRONG"])]
            .groupby(["method", "decision_policy"], dropna=False)
            .agg(
                cases=("case_id", "count"),
                policy_applied=("policy_applied", "mean"),
            )
            .reset_index()
        )
        lines.extend(
            [
                "",
                "## Decision Policy",
                "",
                fmt_table(policy_summary, ["method", "decision_policy", "cases", "policy_applied"]),
            ]
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `exact_accuracy` requires both operation and target memory id to match.",
            "- `candidate_recall` is measured only for UPDATE / DELETE / NOOP.",
            "- ADD cases have no target memory; for OaMem they usually carry an empty candidate set by design.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "raw.jsonl"
    raw_docs, base_cases = load_longmemeval(args.data_path, 0, args.doc_char_limit)
    bundles = build_method_bundles(raw_docs, base_cases, args)
    judge_model = args.judge_model or args.model

    completed = set() if args.no_resume else load_completed(raw_path)
    rows: list[dict[str, Any]] = []
    if raw_path.exists() and not args.no_resume:
        with raw_path.open("r", encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    if args.operation_filter:
        rows = [row for row in rows if row.get("gold_operation") in args.operation_filter]

    pending: list[tuple[MethodBundle, int, UpdateCase]] = []
    for bundle in bundles:
        for case_idx, case in enumerate(bundle.update_cases):
            if not operation_allowed(args, case):
                continue
            if (case.case_id, bundle.method, bundle.query_variant) not in completed:
                pending.append((bundle, case_idx, case))

    with raw_path.open("a", encoding="utf-8") as f:
        if args.workers <= 1:
            for bundle, case_idx, case in pending:
                row = run_one_case(bundle, case_idx, case, args, api_key, judge_model)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
                print(
                    f"{case.case_id} | {bundle.method} | gold={case.gold_operation} "
                    f"pred={row['predicted_operation']} judge={row['judge_label']} "
                    f"target_retrieved={row['target_retrieved']} tokens={row['api_total_tokens']}",
                    flush=True,
                )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [
                    executor.submit(run_one_case, bundle, case_idx, case, args, api_key, judge_model)
                    for bundle, case_idx, case in pending
                ]
                for future in concurrent.futures.as_completed(futures):
                    row = future.result()
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    rows.append(row)
                    print(
                        f"{row['case_id']} | {row['method']} | gold={row['gold_operation']} "
                        f"pred={row['predicted_operation']} judge={row['judge_label']} "
                        f"target_retrieved={row['target_retrieved']} tokens={row['api_total_tokens']}",
                        flush=True,
                    )

    valid_rows = [row for row in rows if row.get("judge_label") in {"CORRECT", "WRONG"}]
    summary = summarize_update_rows(valid_rows)
    metadata = {
        "cases": (
            sum(1 for case in bundles[0].update_cases if operation_allowed(args, case))
            if bundles
            else 0
        ),
        "methods": [bundle.method for bundle in bundles],
        "query_variant": args.query_variant,
        "operation_filter": list(args.operation_filter),
        "distractors": args.distractors,
        "k": args.k,
        "adaptive_budget": args.adaptive_budget,
        "oamem_architecture": "semantic_backbone+update_key_slot_rerank+operation_boundary+status_filter",
        "seed": args.seed,
        "model": args.model,
        "judge_model": judge_model,
        "decision_retries": args.decision_retries,
        "api_retries": args.api_retries,
        "api_timeout": args.api_timeout,
        "api_retry_base_delay": args.api_retry_base_delay,
        "workers": args.workers,
        "oamem_slot_diagnostics": args.oamem_slot_diagnostics,
        "add_boundary_guidance": args.add_boundary_guidance,
        "decision_policy": args.decision_policy,
        "update_verifier_top_n": args.update_verifier_top_n,
        "update_lock_top_n": args.update_lock_top_n,
    }
    return summary, valid_rows, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/longmemeval_s_cleaned.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_hard_update/api_natural"))
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--api-base", default="https://api.deepseek.com")
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--distractors", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--query-variant", choices=VARIANTS, default="natural")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--adaptive-budget", type=int, default=8)
    parser.add_argument("--per-doc-chars", type=int, default=900)
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--tfidf-max-features", type=int, default=80_000)
    parser.add_argument("--keywords-per-doc", type=int, default=35)
    parser.add_argument("--query-terms", type=int, default=16)
    parser.add_argument("--keyword-weight", type=float, default=1.0)
    parser.add_argument("--tag-weight", type=float, default=0.18)
    parser.add_argument("--methods", type=parse_methods, default=parse_methods("Raw RAG,Mem0,MemGPT,Zep,LangMem,OaMem"))
    parser.add_argument("--operation-filter", type=parse_operations, default=parse_operations(""))
    parser.add_argument("--decision-retries", type=int, default=1)
    parser.add_argument(
        "--decision-policy",
        choices=("standard", "update-slot-verify", "update-slot-lock"),
        default="standard",
    )
    parser.add_argument("--update-verifier-top-n", type=int, default=3)
    parser.add_argument("--update-lock-top-n", type=int, default=3)
    parser.add_argument("--api-retries", type=int, default=4)
    parser.add_argument("--api-timeout", type=float, default=180.0)
    parser.add_argument("--api-retry-base-delay", type=float, default=8.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--oamem-slot-diagnostics", action="store_true")
    parser.add_argument("--add-boundary-guidance", action="store_true", default=True)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary, rows, metadata = run(args)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(args.output_dir / "SUMMARY.md", summary, rows, metadata)
    print("\nOverall:")
    print(
        summary[summary.gold_operation == "overall"]
        .sort_values(["exact_accuracy", "judge_accuracy", "avg_api_tokens"], ascending=[False, False, True])
        .to_string(index=False)
    )
    print(f"\nWrote {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

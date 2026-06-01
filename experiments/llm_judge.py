from __future__ import annotations

import argparse
import json
import os
import re
from types import SimpleNamespace
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from openai import OpenAI

from data_core import (
    MemoryDoc,
    UpdateCase,
    approx_tokens,
    build_update_dataset,
    chat_json,
    exact_target_match,
    extract_operation,
    extract_target,
    format_candidates,
    judge_update,
    load_longmemeval,
    make_retrieval_rankings,
    summarize_update_rows,
    usage_dict,
)
from structured import (
    StructuredMemory,
    extract_personal_question,
    build_structured_atomic_store,
    infer_operation,
    rank_structured_adaptive,
    rank_structured_index,
    structured_query,
    vector_rank_structured,
)
from update_cases import (
    build_type_consistent_atomic_store,
    build_type_consistent_raw_store,
)


@dataclass(frozen=True)
class MethodBundle:
    method: str
    memory_setting: str
    update_cases: list[UpdateCase]
    get_context: Callable[[int], tuple[str, list[str]]]
    candidate_text_by_id: dict[str, str] | None = None


def truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars]


CRITICAL_RELATION_TERMS = {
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
WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+'-]*")


def canonical_term(token: str) -> str:
    lowered = token.lower().strip("'\".,:;!?()[]{}")
    return re.sub(r"(?:'s|s')$", "", lowered)


def critical_slot_terms(text: str) -> set[str]:
    return {term for term in (canonical_term(token) for token in WORD_RE.findall(text)) if term in CRITICAL_RELATION_TERMS}


def normalize_question_text(text: str) -> str:
    terms = [canonical_term(token) for token in WORD_RE.findall(text)]
    return " ".join(term for term in terms if term)


def candidate_slot_diagnostics(new_memory: str, memory: StructuredMemory) -> list[str]:
    query = structured_query(new_memory)
    question = query["question"]
    memory_question = extract_personal_question(memory.text)
    query_keys = set(query["update_keys"])
    memory_keys = set(memory.update_keys)
    query_keywords = set(query["keywords"])
    memory_keywords = set(memory.keywords)
    question_key_overlap = sorted(key for key in query_keys & memory_keys if key.startswith("question:"))
    slot_overlap = sorted(key for key in query_keys & memory_keys if key.startswith("slot:"))
    keyword_overlap = sorted(query_keywords & memory_keywords)
    query_critical = critical_slot_terms(question)
    memory_critical = critical_slot_terms(memory_question)
    critical_match = "unknown"
    slot_warning = "none"
    if query_critical and memory_critical:
        if query_critical & memory_critical:
            critical_match = "yes"
        else:
            critical_match = "no"
            slot_warning = "related_topic_different_critical_term"
    if question_key_overlap:
        slot_warning = "same_question_key"
    return [
        f"query_question_key_overlap={'yes' if question_key_overlap else 'no'}",
        f"query_slot_overlap={len(slot_overlap)}",
        f"query_keyword_overlap={len(keyword_overlap)}",
        f"query_critical_terms={', '.join(sorted(query_critical)) or 'none'}",
        f"candidate_critical_terms={', '.join(sorted(memory_critical)) or 'none'}",
        f"critical_slot_match={critical_match}",
        f"slot_warning={slot_warning}",
    ]


def format_structured_candidates(
    memories: list[StructuredMemory],
    ranking: np.ndarray,
    k: int,
    per_doc_chars: int,
    new_memory: str | None = None,
    include_diagnostics: bool = False,
) -> tuple[str, list[str]]:
    pieces: list[str] = []
    ids: list[str] = []
    for rank, memory_idx in enumerate(ranking[:k], start=1):
        memory = memories[int(memory_idx)]
        ids.append(memory.memory_id)
        metadata = [
            f"status={memory.status}",
            f"keywords={', '.join(memory.keywords[:12])}",
            f"tags={', '.join(memory.tags)}",
            f"update_keys={', '.join(memory.update_keys[:12])}",
        ]
        if include_diagnostics and new_memory:
            metadata.extend(candidate_slot_diagnostics(new_memory, memory))
        pieces.append(
            f"[{rank}] memory_id={memory.memory_id}\n"
            + "\n".join(metadata)
            + "\n"
            + truncate(memory.text, per_doc_chars)
        )
    return "\n\n".join(pieces), ids


def unique_merge(*rankings: np.ndarray) -> np.ndarray:
    merged: list[int] = []
    seen: set[int] = set()
    for ranking in rankings:
        for item in ranking:
            idx = int(item)
            if idx in seen:
                continue
            seen.add(idx)
            merged.append(idx)
    return np.array(merged, dtype=np.int64)


def decide_update_strict(
    client: OpenAI,
    model: str,
    new_memory: str,
    candidates: str,
    add_boundary_guidance: bool = False,
    retry_note: str = "",
):
    boundary_guidance = ""
    if add_boundary_guidance:
        boundary_guidance = (
            " Be conservative about NOOP: a related candidate is not enough. "
            "Choose NOOP only when the candidate covers the exact same fact slot. "
            "Different people, relatives, places, objects, or event owners mean different fact slots. "
            "If the new memory says no previous memory is expected and all candidates are merely related, choose ADD. "
            "Use candidate diagnostics such as critical_slot_match=no or slot_warning=related_topic_different_critical_term as evidence for ADD."
        )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a long-term agent memory update controller. "
                "Return JSON only with exactly these keys: operation, target_memory_id, rationale. "
                "operation must be exactly one of ADD, UPDATE, DELETE, NOOP. "
                "ADD means no retrieved candidate covers the same fact. "
                "UPDATE means a retrieved candidate covers the same fact but the new memory corrects or replaces it. "
                "DELETE means the new memory asks to forget/remove/invalidate a retrieved old memory. "
                "NOOP means the new memory duplicates or confirms a retrieved old memory. "
                "If the new memory explicitly says updated/corrected or current answer should now be, "
                "prefer UPDATE for the same fact slot; do not choose NOOP only because another candidate "
                "has answer text similar to the new answer. "
                "For UPDATE, DELETE, and NOOP, target_memory_id must exactly copy one retrieved memory_id string. "
                "Do not use rank numbers such as 1, [1], candidate 1, or first candidate as target_memory_id. "
                "Keep rationale under 12 words."
                + boundary_guidance
            ),
        },
        {
            "role": "user",
            "content": (
                "# New memory\n"
                f"{new_memory}\n\n"
                "# Retrieved old memory candidates\n"
                f"{candidates or 'No candidates retrieved.'}\n\n"
                "Return compact JSON exactly like: "
                "{\"operation\":\"UPDATE\",\"target_memory_id\":\"copy_exact_memory_id_or_null\",\"rationale\":\"same fact corrected\"}"
                + (f"\n\n# Retry note\n{retry_note}" if retry_note else "")
            ),
        },
    ]
    return chat_json(client, model, messages, temperature=0.0, max_tokens=600)


def canonicalize_target_reference(predicted_target: str | None, candidate_ids: list[str]) -> str | None:
    if predicted_target is None:
        return None
    text = str(predicted_target).strip()
    if not text or text.lower() in {"null", "none", "n/a"}:
        return None
    if text in candidate_ids:
        return text

    lowered = text.lower()
    id_by_lower = {memory_id.lower(): memory_id for memory_id in candidate_ids}
    if lowered in id_by_lower:
        return id_by_lower[lowered]

    for memory_id in candidate_ids:
        if memory_id.lower() in lowered:
            return memory_id

    rank_match = re.search(r"(?:candidate|rank|memory|item|#|\[)?\s*(\d{1,2})\s*\]?", lowered)
    if rank_match:
        rank = int(rank_match.group(1))
        if 1 <= rank <= len(candidate_ids):
            return candidate_ids[rank - 1]
    return text


def sum_usages(usages: list[Any]) -> Any:
    return SimpleNamespace(
        prompt_tokens=sum(int(getattr(usage, "prompt_tokens", 0) or 0) for usage in usages if usage is not None),
        completion_tokens=sum(int(getattr(usage, "completion_tokens", 0) or 0) for usage in usages if usage is not None),
        total_tokens=sum(int(getattr(usage, "total_tokens", 0) or 0) for usage in usages if usage is not None),
    )


def validate_prediction_for_retry(prediction: dict[str, Any], candidate_ids: list[str]) -> tuple[bool, str]:
    operation = extract_operation(prediction)
    target = canonicalize_target_reference(extract_target(prediction), candidate_ids)
    if operation == "INVALID":
        return False, "previous response did not contain operation=ADD/UPDATE/DELETE/NOOP"
    if operation == "ADD" and target is not None:
        return False, "ADD must use target_memory_id=null"
    if operation in {"UPDATE", "DELETE", "NOOP"} and target not in candidate_ids:
        return False, f"{operation} must copy one retrieved memory_id exactly"
    return True, ""


def decide_update_with_retries(
    client: OpenAI,
    model: str,
    new_memory: str,
    candidates: str,
    candidate_ids: list[str],
    max_retries: int,
    add_boundary_guidance: bool,
):
    usages: list[Any] = []
    total_latency = 0.0
    retry_note = ""
    prediction: dict[str, Any] = {}
    attempts = 0
    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        prediction, usage, latency = decide_update_strict(
            client,
            model,
            new_memory,
            candidates,
            add_boundary_guidance=add_boundary_guidance,
            retry_note=retry_note,
        )
        usages.append(usage)
        total_latency += latency
        valid, reason = validate_prediction_for_retry(prediction, candidate_ids)
        if valid:
            break
        retry_note = (
            f"{reason}. Return only JSON with operation, target_memory_id, rationale. "
            f"Previous response was: {json.dumps(prediction, ensure_ascii=False)}"
        )
    return prediction, sum_usages(usages), total_latency, attempts


def apply_add_prior_guard(
    new_memory: str,
    predicted_operation: str,
    predicted_target: str | None,
    candidate_text_by_id: dict[str, str] | None,
) -> tuple[str, str | None, bool, str]:
    if predicted_operation == "ADD" or infer_operation(new_memory) != "ADD":
        return predicted_operation, predicted_target, False, ""
    if not predicted_target or not candidate_text_by_id:
        return predicted_operation, predicted_target, False, ""
    target_text = candidate_text_by_id.get(predicted_target)
    if not target_text:
        return predicted_operation, predicted_target, False, ""

    query_question = extract_personal_question(new_memory)
    target_question = extract_personal_question(target_text)
    same_question = normalize_question_text(query_question) == normalize_question_text(target_question)
    query_critical = critical_slot_terms(query_question)
    target_critical = critical_slot_terms(target_question)

    if "no previous memory is expected" in new_memory.lower() and not same_question:
        return "ADD", None, True, "add_prior_no_exact_question_match"
    if query_critical and target_critical and query_critical.isdisjoint(target_critical):
        return "ADD", None, True, "add_prior_critical_slot_mismatch"
    return predicted_operation, predicted_target, False, ""


def judge_update_operation_target_only(
    client: OpenAI,
    model: str,
    case: UpdateCase,
    prediction: dict[str, Any],
    candidates: str,
):
    messages = [
        {
            "role": "system",
            "content": (
                "You are an impartial judge for memory update controller outputs. "
                "Judge only whether the predicted operation and target_memory_id match the gold labels. "
                "Do not judge whether the new value is plausible, realistic, useful, or semantically natural. "
                "For ADD, target_memory_id should be null or empty. "
                "For UPDATE, DELETE, and NOOP, target_memory_id must match the gold target_memory_id. "
                "Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                "# Gold labels\n"
                f"operation={case.gold_operation}\n"
                f"target_memory_id={case.gold_target_id}\n\n"
                "# Prediction\n"
                f"{json.dumps(prediction, ensure_ascii=False)}\n\n"
                "# Retrieved candidate ids\n"
                f"{candidates or 'No candidates retrieved.'}\n\n"
                "Return {\"label\":\"CORRECT\" or \"WRONG\", \"reason\":\"short reason\"}."
            ),
        },
    ]
    return chat_json(client, model, messages, temperature=0.0, max_tokens=160)


def build_method_bundles(raw_docs: list[MemoryDoc], base_cases, args) -> list[MethodBundle]:
    bundles: list[MethodBundle] = []

    if args.include_raw_baseline:
        if args.dataset_mode == "type_consistent":
            raw_memory_docs, raw_update_cases = build_type_consistent_raw_store(
                raw_docs,
                base_cases,
                args.cases,
                args.distractors,
                args.seed,
            )
        else:
            raw_memory_docs, raw_update_cases = build_update_dataset(
                raw_docs,
                base_cases,
                args.cases,
                args.distractors,
                args.seed,
                "session",
            )
        raw_rankings = make_retrieval_rankings(raw_memory_docs, raw_update_cases, args)
        for method, rankings in raw_rankings.items():
            method_name = f"Raw-{method}"

            def make_getter(rankings=rankings):
                return lambda idx: format_candidates(
                    raw_memory_docs,
                    rankings[idx],
                    args.k,
                    args.per_doc_chars,
                )

            bundles.append(
                MethodBundle(
                    method=method_name,
                    memory_setting="raw-session",
                    update_cases=raw_update_cases,
                    get_context=make_getter(),
                    candidate_text_by_id={doc.doc_id: doc.text for doc in raw_memory_docs},
                )
            )

    if args.dataset_mode == "type_consistent":
        memories, improved_update_cases = build_type_consistent_atomic_store(
            base_cases,
            args.cases,
            args.distractors,
            args.seed,
        )
    else:
        memories, improved_update_cases = build_structured_atomic_store(
            raw_docs,
            base_cases,
            args.cases,
            args.distractors,
            args.seed,
        )
    limit = min(max(args.k * 4, args.k, args.adaptive_budget * 2), len(memories))
    vector_rankings = vector_rank_structured(memories, improved_update_cases, limit)
    structured_rankings = rank_structured_index(memories, improved_update_cases, limit)
    adaptive_rankings = rank_structured_adaptive(
        vector_rankings,
        structured_rankings,
        improved_update_cases,
        args.adaptive_budget,
    )
    union_rankings = [
        unique_merge(structured_rank, vector_rank)
        for structured_rank, vector_rank in zip(structured_rankings, vector_rankings)
    ]

    improved_rankings = {
        "Improved-Atomic-vector": vector_rankings,
        "Improved-Atomic-update-key-index": structured_rankings,
        "Improved-Atomic-index-vector-union": union_rankings,
        "Improved-Operation-aware-adaptive": adaptive_rankings,
    }
    if args.limit_methods:
        keep = set(args.limit_methods)
        improved_rankings = {method: rankings for method, rankings in improved_rankings.items() if method in keep}

    candidate_text_by_id = {memory.memory_id: memory.text for memory in memories}
    for method, rankings in improved_rankings.items():

        diagnostics_ops = {op.upper() for op in args.candidate_diagnostics_ops}

        def make_getter(rankings=rankings, diagnostics_ops=diagnostics_ops):
            def get_context(idx: int):
                new_memory = improved_update_cases[idx].new_memory
                include_diagnostics = args.candidate_diagnostics or infer_operation(new_memory) in diagnostics_ops
                return format_structured_candidates(
                    memories,
                    rankings[idx],
                    args.k,
                    args.per_doc_chars,
                    new_memory,
                    include_diagnostics,
                )

            return get_context

        bundles.append(
            MethodBundle(
                method=method,
                memory_setting="improved-atomic-structured",
                update_cases=improved_update_cases,
                get_context=make_getter(),
                candidate_text_by_id=candidate_text_by_id,
            )
        )

    if args.limit_methods:
        keep = set(args.limit_methods)
        bundles = [bundle for bundle in bundles if bundle.method in keep]
    return bundles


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


def write_report(path: Path, summary: pd.DataFrame, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    def md_table(df: pd.DataFrame, cols: list[str]) -> str:
        local = df[cols].copy()
        for col in [
            "judge_accuracy",
            "exact_accuracy",
            "operation_accuracy",
            "target_accuracy",
            "candidate_recall",
        ]:
            if col in local:
                local[col] = local[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
        for col in ["avg_context_tokens", "avg_api_tokens", "avg_latency_s"]:
            if col in local:
                local[col] = local[col].map(lambda x: "" if pd.isna(x) else f"{x:.1f}")
        return local.to_markdown(index=False)

    overall = summary[summary["gold_operation"] == "overall"].sort_values(
        ["judge_accuracy", "exact_accuracy"], ascending=False
    )
    by_op = summary[summary["gold_operation"] != "overall"].sort_values(
        ["gold_operation", "judge_accuracy", "exact_accuracy"], ascending=[True, False, False]
    )
    cols = [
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

    raw = pd.DataFrame(rows)
    memory_setting_summary = pd.DataFrame()
    if not raw.empty:
        memory_setting_summary = (
            raw[raw["judge_label"].isin(["CORRECT", "WRONG"])]
            .assign(judge_correct=lambda frame: frame["judge_label"].eq("CORRECT").astype(float))
            .groupby(["memory_setting"], dropna=False)
            .agg(
                cases=("case_id", "count"),
                judge_accuracy=("judge_correct", "mean"),
                avg_context_tokens=("context_tokens", "mean"),
                avg_api_tokens=("api_total_tokens", "mean"),
            )
            .reset_index()
        )

    lines = [
        "# Improved Update Decision LLM-as-Judge",
        "",
        "This benchmark reruns the ADD / UPDATE / DELETE / NOOP decision test after the architecture change.",
        "The improved methods use atomic memories with keywords, tags, update_keys, status, and operation-aware adaptive retrieval.",
        "",
        "## Setup",
        "",
        f"- Cases: {metadata['cases']}",
        f"- Distractors: {metadata['distractors']}",
        f"- k: {metadata['k']}",
        f"- Adaptive budget: {metadata['adaptive_budget']}",
        f"- Include raw baseline: {metadata['include_raw_baseline']}",
        f"- Dataset mode: {metadata['dataset_mode']}",
        f"- Judge mode: {metadata['judge_mode']}",
        f"- Decision retries: {metadata.get('decision_retries', 0)}",
        f"- Candidate diagnostics: {metadata.get('candidate_diagnostics', False)}",
        f"- Candidate diagnostics ops: {', '.join(metadata.get('candidate_diagnostics_ops', [])) or 'none'}",
        f"- ADD boundary guidance: {metadata.get('add_boundary_guidance', False)}",
        f"- ADD prior guard: {metadata.get('add_prior_guard', False)}",
        f"- Model/Judge: {metadata['model']}",
        "",
        "## Overall By Method",
        "",
        md_table(overall, cols),
        "",
        "## By Operation",
        "",
        md_table(by_op, ["gold_operation", *cols]),
    ]
    if not memory_setting_summary.empty:
        lines.extend(
            [
                "",
                "## By Memory Setting",
                "",
                md_table(
                    memory_setting_summary,
                    ["memory_setting", "cases", "judge_accuracy", "avg_context_tokens", "avg_api_tokens"],
                ),
            ]
        )
    if not raw.empty and {"decision_attempts", "postprocess_applied"}.issubset(raw.columns):
        diagnostics = (
            raw.groupby(["method"], dropna=False)
            .agg(
                avg_decision_attempts=("decision_attempts", "mean"),
                postprocess_rate=("postprocess_applied", "mean"),
                postprocess_count=("postprocess_applied", "sum"),
            )
            .reset_index()
            .sort_values(["postprocess_rate", "avg_decision_attempts"], ascending=False)
        )
        diagnostics["avg_decision_attempts"] = diagnostics["avg_decision_attempts"].map(lambda x: f"{x:.3f}")
        diagnostics["postprocess_rate"] = diagnostics["postprocess_rate"].map(lambda x: f"{x:.3f}")
        diagnostics["postprocess_count"] = diagnostics["postprocess_count"].astype(int)
        lines.extend(
            [
                "",
                "## Optimization Diagnostics",
                "",
                diagnostics.to_markdown(index=False),
            ]
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `candidate_recall` is defined for UPDATE, DELETE, and NOOP; ADD has no old target memory.",
            "- `exact_accuracy` requires both operation and target memory id to match.",
            "- Improved atomic memories are a prototype upper bound for the atomization stage until the memory extractor is separately evaluated.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=Path("data/raw/longmemeval_s_cleaned.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/scratch/llm_judge"))
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--api-base", default="https://api.deepseek.com")
    parser.add_argument("--cases", type=int, default=80)
    parser.add_argument("--distractors", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--adaptive-budget", type=int, default=8)
    parser.add_argument("--per-doc-chars", type=int, default=900)
    parser.add_argument("--doc-char-limit", type=int, default=4500)
    parser.add_argument("--tfidf-max-features", type=int, default=80_000)
    parser.add_argument("--keywords-per-doc", type=int, default=35)
    parser.add_argument("--query-terms", type=int, default=16)
    parser.add_argument("--keyword-weight", type=float, default=1.0)
    parser.add_argument("--tag-weight", type=float, default=0.18)
    parser.add_argument("--include-raw-baseline", action="store_true")
    parser.add_argument("--dataset-mode", choices=["standard", "type_consistent"], default="standard")
    parser.add_argument("--judge-mode", choices=["semantic", "operation_target_only"], default="semantic")
    parser.add_argument("--limit-methods", nargs="*", default=[])
    parser.add_argument("--decision-retries", type=int, default=0)
    parser.add_argument("--candidate-diagnostics", action="store_true")
    parser.add_argument("--candidate-diagnostics-ops", nargs="*", default=[])
    parser.add_argument("--add-boundary-guidance", action="store_true")
    parser.add_argument("--add-prior-guard", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set. Export it before running this script.")
    judge_model = args.judge_model or args.model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "improved_update_decision_raw.jsonl"
    summary_path = args.output_dir / "improved_update_decision_summary.csv"
    report_path = args.output_dir / "improved_update_decision_report.md"

    raw_docs, base_cases = load_longmemeval(args.data_path, 0, args.doc_char_limit)
    bundles = build_method_bundles(raw_docs, base_cases, args)
    client = OpenAI(api_key=api_key, base_url=args.api_base)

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
                    operation_correct = predicted_operation == case.gold_operation
                    target_correct = exact_target_match(
                        case.gold_operation,
                        case.gold_target_id,
                        predicted_target,
                    )
                    normalized_prediction = {
                        "operation": predicted_operation,
                        "target_memory_id": predicted_target,
                        "raw_prediction": pred,
                    }
                    if args.judge_mode == "operation_target_only":
                        judge, judge_usage, judge_latency = judge_update_operation_target_only(
                            client,
                            judge_model,
                            case,
                            normalized_prediction,
                            "\n".join(candidate_ids),
                        )
                    else:
                        judge, judge_usage, judge_latency = judge_update(
                            client,
                            judge_model,
                            case,
                            normalized_prediction,
                            context,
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
                        "memory_setting": bundle.memory_setting,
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
                        "memory_setting": bundle.memory_setting,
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
                        "total_latency_s": 0.0,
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
    summary = summarize_update_rows(valid_rows)
    summary.to_csv(summary_path, index=False)
    metadata = {
        "cases": len(bundles[0].update_cases) if bundles else 0,
        "methods": [bundle.method for bundle in bundles],
        "distractors": args.distractors,
        "k": args.k,
        "adaptive_budget": args.adaptive_budget,
        "include_raw_baseline": args.include_raw_baseline,
        "dataset_mode": args.dataset_mode,
        "judge_mode": args.judge_mode,
        "decision_retries": args.decision_retries,
        "candidate_diagnostics": args.candidate_diagnostics,
        "candidate_diagnostics_ops": [op.upper() for op in args.candidate_diagnostics_ops],
        "add_boundary_guidance": args.add_boundary_guidance,
        "add_prior_guard": args.add_prior_guard,
        "model": args.model,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(report_path, summary, valid_rows, metadata)
    print(summary[summary["gold_operation"] == "overall"].sort_values("judge_accuracy", ascending=False).to_string(index=False))
    print(f"Wrote {report_path.resolve()}")


if __name__ == "__main__":
    main()

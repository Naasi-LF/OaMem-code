from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


OPERATIONS = ("ADD", "UPDATE", "DELETE", "NOOP")
JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_+'-]{2,}")
ANY_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
DATE_RE = re.compile(r"\b\d{4}/\d{2}/\d{2}\b|\b\d{1,2}:\d{2}\b")

TAG_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("preference", ("prefer", "favorite", "like", "love", "enjoy", "interested in")),
    ("preference_change", ("instead", "changed", "switched", "no longer", "now", "updated")),
    ("status_update", ("status", "progress", "finished", "completed", "started", "cancelled")),
    ("temporal", ("first", "last", "before", "after", "when", "date", "time", "week", "month", "year")),
    ("location", ("city", "country", "address", "home", "office", "travel", "trip", "flight")),
    ("health", ("doctor", "health", "fitness", "diet", "sleep", "medicine", "workout", "pain")),
    ("work", ("work", "job", "project", "meeting", "client", "manager", "deadline", "career")),
    ("education", ("degree", "course", "class", "school", "university", "exam", "study")),
    ("finance", ("budget", "price", "cost", "salary", "bank", "payment", "subscription", "tax")),
    ("food", ("food", "recipe", "restaurant", "dinner", "lunch", "breakfast", "vegan", "coffee")),
    ("tech", ("phone", "computer", "software", "app", "router", "internet", "device", "python")),
    ("relationship", ("friend", "family", "wife", "husband", "partner", "mother", "father", "child")),
    ("constraint", ("must", "cannot", "can't", "need to", "required", "allergic", "avoid", "only")),
]


@dataclass(frozen=True)
class MemoryDoc:
    doc_id: str
    text: str
    date: str


@dataclass(frozen=True)
class QueryCase:
    query_id: str
    question_type: str
    question: str
    answer: str
    relevant_doc_ids: tuple[str, ...]
    haystack_doc_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class UpdateCase:
    case_id: str
    source_query_id: str
    source_question_type: str
    new_memory: str
    gold_operation: str
    gold_target_id: str | None
    gold_target_text: str | None
    question: str
    gold_answer: str


def truncate_text(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit]


def flatten_session(session: list[dict], char_limit: int) -> str:
    turns: list[str] = []
    for turn in session:
        role = str(turn.get("role", "")).strip() or "unknown"
        content = str(turn.get("content", "")).strip()
        if content:
            turns.append(f"{role}: {content}")
    return truncate_text("\n".join(turns), char_limit)


def load_longmemeval(path: Path, max_items: int, doc_char_limit: int) -> tuple[list[MemoryDoc], list[QueryCase]]:
    with path.open("r", encoding="utf-8") as f:
        raw_items = json.load(f)
    if max_items > 0:
        raw_items = raw_items[:max_items]

    docs_by_id: dict[str, MemoryDoc] = {}
    cases: list[QueryCase] = []
    for item in raw_items:
        session_ids = item["haystack_session_ids"]
        dates = item["haystack_dates"]
        sessions = item["haystack_sessions"]
        for session_id, date, session in zip(session_ids, dates, sessions):
            if session_id not in docs_by_id:
                docs_by_id[session_id] = MemoryDoc(
                    doc_id=str(session_id),
                    text=flatten_session(session, doc_char_limit),
                    date=str(date),
                )

        relevant = tuple(str(x) for x in item["answer_session_ids"])
        cases.append(
            QueryCase(
                query_id=str(item["question_id"]),
                question_type=str(item["question_type"]),
                question=str(item["question"]),
                answer=str(item.get("answer", "")),
                relevant_doc_ids=relevant,
                haystack_doc_ids=tuple(str(x) for x in session_ids),
            )
        )
    return list(docs_by_id.values()), cases


def infer_tags(text: str, date: str = "") -> set[str]:
    lowered = f"{text} {date}".lower()
    tags = {tag for tag, patterns in TAG_RULES if any(pattern in lowered for pattern in patterns)}
    if DATE_RE.search(lowered):
        tags.add("temporal")
    if not tags:
        tags.add("general")
    return tags


def top_sparse_indices(row, limit: int) -> list[tuple[int, float]]:
    if row.nnz == 0:
        return []
    data = row.data
    indices = row.indices
    if len(indices) <= limit:
        order = np.argsort(-data)
    else:
        top = np.argpartition(-data, limit - 1)[:limit]
        order = top[np.argsort(-data[top])]
    return [(int(indices[i]), float(data[i])) for i in order]


def build_keyword_index(tfidf_matrix, docs: list[MemoryDoc], keywords_per_doc: int):
    keyword_index: dict[int, list[tuple[int, float]]] = defaultdict(list)
    doc_keywords: list[set[int]] = []
    for doc_idx in range(tfidf_matrix.shape[0]):
        top_terms = top_sparse_indices(tfidf_matrix.getrow(doc_idx), keywords_per_doc)
        doc_keywords.append({term for term, _score in top_terms})
        for term, score in top_terms:
            keyword_index[term].append((doc_idx, score))

    tag_index: dict[str, list[int]] = defaultdict(list)
    doc_tags: list[set[str]] = []
    for doc_idx, doc in enumerate(docs):
        tags = infer_tags(doc.text, doc.date)
        doc_tags.append(tags)
        for tag in tags:
            tag_index[tag].append(doc_idx)
    return keyword_index, tag_index, doc_keywords, doc_tags


def top_order(scores: np.ndarray, top_n: int) -> np.ndarray:
    if top_n >= scores.shape[0]:
        return np.argsort(-scores)
    top = np.argpartition(-scores, top_n - 1)[:top_n]
    return top[np.argsort(-scores[top])]


def rank_vector_scores(query_matrix, doc_matrix, top_n: int) -> list[np.ndarray]:
    rankings: list[np.ndarray] = []
    for row_idx in range(query_matrix.shape[0]):
        scores = query_matrix.getrow(row_idx) @ doc_matrix.T
        dense = np.asarray(scores.toarray()).ravel()
        rankings.append(top_order(dense, top_n))
    return rankings


def rank_index_scores(
    query_matrix,
    queries: list[QueryCase],
    keyword_index: dict[int, list[tuple[int, float]]],
    tag_index: dict[str, list[int]],
    idf: np.ndarray,
    top_n: int,
    query_terms_per_case: int,
    keyword_weight: float,
    tag_weight: float,
) -> list[np.ndarray]:
    rankings: list[np.ndarray] = []
    for query_idx, case in enumerate(queries):
        scores: Counter[int] = Counter()
        for term_idx, query_score in top_sparse_indices(query_matrix.getrow(query_idx), query_terms_per_case):
            term_boost = keyword_weight * (1.0 + math.log1p(idf[term_idx])) * max(query_score, 0.05)
            for doc_idx, doc_score in keyword_index.get(term_idx, ()):
                scores[doc_idx] += term_boost * (0.35 + doc_score)

        for tag in infer_tags(case.question):
            for doc_idx in tag_index.get(tag, ()):
                scores[doc_idx] += tag_weight

        rankings.append(np.array([idx for idx, _score in scores.most_common(top_n)], dtype=np.int64))
    return rankings


def approx_tokens(text: str) -> int:
    return len(ANY_TOKEN_RE.findall(text))


def truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars]


def fact_memory(question: str, answer: str) -> str:
    return (
        "Stored user memory. "
        f"This memory answers the personal question: \"{question}\" "
        f"Stored answer: \"{answer}\"."
    )


def new_memory_for_operation(operation: str, question: str, answer: str) -> str:
    if operation == "ADD":
        return (
            "New user memory. No previous memory is expected for this fact. "
            f"Personal question: \"{question}\" Current answer: \"{answer}\"."
        )
    if operation == "UPDATE":
        return (
            "The user provided an updated/corrected fact. "
            f"Personal question: \"{question}\" Current answer should now be: \"{answer}\"."
        )
    if operation == "DELETE":
        return (
            "The user asked to forget or remove an existing memory. "
            f"Remove the stored memory about this personal question: \"{question}\"."
        )
    if operation == "NOOP":
        return (
            "The user confirmed an already stored fact. "
            f"Personal question: \"{question}\" Confirmed answer: \"{answer}\"."
        )
    raise ValueError(operation)


def select_balanced_cases(cases: list[QueryCase], total_cases: int, seed: int) -> list[QueryCase]:
    rng = random.Random(seed)
    by_type: dict[str, list[QueryCase]] = {}
    for case in cases:
        by_type.setdefault(case.question_type, []).append(case)
    for group in by_type.values():
        rng.shuffle(group)

    selected: list[QueryCase] = []
    while len(selected) < total_cases and any(by_type.values()):
        for question_type in sorted(by_type):
            if by_type[question_type] and len(selected) < total_cases:
                selected.append(by_type[question_type].pop())
    return selected


def build_update_dataset(
    raw_docs: list[MemoryDoc],
    base_cases: list[QueryCase],
    total_cases: int,
    distractors: int,
    seed: int,
    target_mode: str,
) -> tuple[list[MemoryDoc], list[UpdateCase]]:
    rng = random.Random(seed)
    selectable = [case for case in base_cases if case.relevant_doc_ids] if target_mode == "session" else base_cases
    selected = select_balanced_cases(selectable, total_cases, seed)
    selected_ids = {case.query_id for case in selected}
    distractor_pool = [case for case in base_cases if case.query_id not in selected_ids and case.answer]
    rng.shuffle(distractor_pool)
    raw_docs_by_id = {doc.doc_id: doc for doc in raw_docs}

    memory_docs: list[MemoryDoc] = []
    update_cases: list[UpdateCase] = []
    all_answers = [case.answer for case in base_cases if case.answer]
    selected_target_source_ids: set[str] = set()

    for i, case in enumerate(selected):
        operation = OPERATIONS[i % len(OPERATIONS)]
        target_id: str | None = None
        target_text: str | None = None
        if operation != "ADD":
            target_id = f"target_{case.query_id}_{operation.lower()}"
            if target_mode == "session":
                source_id = next((x for x in case.relevant_doc_ids if x in raw_docs_by_id), None)
                if source_id is None:
                    continue
                selected_target_source_ids.add(source_id)
                target_text = raw_docs_by_id[source_id].text
            else:
                if operation == "UPDATE":
                    old_answer = rng.choice(all_answers)
                    for _ in range(20):
                        if old_answer != case.answer:
                            break
                        old_answer = rng.choice(all_answers)
                    target_text = fact_memory(case.question, old_answer)
                else:
                    target_text = fact_memory(case.question, case.answer)
            memory_docs.append(MemoryDoc(doc_id=target_id, text=target_text, date="synthetic-target"))

        new_answer = case.answer
        if operation == "UPDATE":
            new_answer = rng.choice(all_answers)
            for _ in range(20):
                if new_answer != case.answer:
                    break
                new_answer = rng.choice(all_answers)
        update_cases.append(
            UpdateCase(
                case_id=f"upd_{i:04d}_{operation.lower()}",
                source_query_id=case.query_id,
                source_question_type=case.question_type,
                new_memory=new_memory_for_operation(operation, case.question, new_answer),
                gold_operation=operation,
                gold_target_id=target_id,
                gold_target_text=target_text,
                question=case.question,
                gold_answer=new_answer,
            )
        )

    if target_mode == "session":
        raw_distractors = [doc for doc in raw_docs if doc.doc_id not in selected_target_source_ids]
        rng.shuffle(raw_distractors)
        for doc in raw_distractors[:distractors]:
            memory_docs.append(MemoryDoc(doc_id=f"distractor_{doc.doc_id}", text=doc.text, date=doc.date))
    else:
        for case in distractor_pool[:distractors]:
            memory_docs.append(
                MemoryDoc(
                    doc_id=f"distractor_{case.query_id}",
                    text=fact_memory(case.question, case.answer),
                    date="synthetic-distractor",
                )
            )

    rng.shuffle(memory_docs)
    return memory_docs, update_cases


def make_retrieval_rankings(memory_docs: list[MemoryDoc], update_cases: list[UpdateCase], args):
    doc_texts = [f"{doc.date}\n{doc.text}" for doc in memory_docs]
    query_texts = [case.new_memory for case in update_cases]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        max_features=args.tfidf_max_features,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    doc_matrix = vectorizer.fit_transform(doc_texts)
    query_matrix = vectorizer.transform(query_texts)
    keyword_index, tag_index, _doc_keywords, _doc_tags = build_keyword_index(
        doc_matrix, memory_docs, args.keywords_per_doc
    )
    query_cases = [
        QueryCase(
            query_id=case.case_id,
            question_type=case.gold_operation,
            question=case.new_memory,
            answer=case.gold_operation,
            relevant_doc_ids=tuple([case.gold_target_id] if case.gold_target_id else []),
        )
        for case in update_cases
    ]
    max_rank = min(max(args.k * 4, args.k), len(memory_docs))
    vector_rankings = rank_vector_scores(query_matrix, doc_matrix, max_rank)
    index_rankings = rank_index_scores(
        query_matrix,
        query_cases,
        keyword_index,
        tag_index,
        vectorizer.idf_,
        max_rank,
        args.query_terms,
        args.keyword_weight,
        args.tag_weight,
    )

    union_rankings = []
    for vector_rank, index_rank in zip(vector_rankings, index_rankings):
        seen: set[int] = set()
        merged: list[int] = []
        for ranking in (vector_rank, index_rank):
            for doc_idx in ranking:
                idx = int(doc_idx)
                if idx not in seen:
                    seen.add(idx)
                    merged.append(idx)
        union_rankings.append(np.array(merged, dtype=np.int64))
    return {
        "Vector-only/TFIDF": vector_rankings,
        "Index-keyword+tag": index_rankings,
        "Index+Vector/Union": union_rankings,
    }


def format_candidates(memory_docs: list[MemoryDoc], ranking: np.ndarray, k: int, per_doc_chars: int) -> tuple[str, list[str]]:
    pieces: list[str] = []
    ids: list[str] = []
    for rank, doc_idx in enumerate(ranking[:k], start=1):
        doc = memory_docs[int(doc_idx)]
        ids.append(doc.doc_id)
        pieces.append(f"[{rank}] memory_id={doc.doc_id}\n{truncate(doc.text, per_doc_chars)}")
    return "\n\n".join(pieces), ids


def chat_json(client: OpenAI, model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int):
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        extra_body={"thinking": {"type": "disabled"}},
    )
    elapsed = time.perf_counter() - started
    content = response.choices[0].message.content or "{}"
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = JSON_RE.search(content)
        parsed = json.loads(match.group(0)) if match else {"raw": content}
    return parsed, response.usage, elapsed


def judge_update(client: OpenAI, model: str, case: UpdateCase, prediction: dict[str, Any], candidates: str):
    messages = [
        {
            "role": "system",
            "content": (
                "You are an impartial judge for memory update decisions. "
                "Use the gold operation and gold target as ground truth. "
                "Mark CORRECT only if the predicted operation is right and the target memory is right. "
                "For ADD, the target should be null or empty. Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                "# New memory\n"
                f"{case.new_memory}\n\n"
                "# Retrieved candidates\n"
                f"{candidates or 'No candidates retrieved.'}\n\n"
                "# Gold\n"
                f"operation={case.gold_operation}\n"
                f"target_memory_id={case.gold_target_id}\n"
                f"target_memory_text={case.gold_target_text}\n\n"
                "# Prediction\n"
                f"{json.dumps(prediction, ensure_ascii=False)}\n\n"
                "Return {\"label\":\"CORRECT\" or \"WRONG\", \"reason\":\"short reason\"}."
            ),
        },
    ]
    return chat_json(client, model, messages, temperature=0.0, max_tokens=180)


def usage_dict(usage: Any, prefix: str) -> dict[str, int]:
    if usage is None:
        return {
            f"{prefix}_prompt_tokens": 0,
            f"{prefix}_completion_tokens": 0,
            f"{prefix}_total_tokens": 0,
        }
    return {
        f"{prefix}_prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        f"{prefix}_completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        f"{prefix}_total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }


def normalize_operation(value: Any) -> str:
    raw = str(value or "").strip().upper()
    compact = re.sub(r"[^A-Z]", "", raw)
    aliases = {
        "NOOP": "NOOP",
        "NOOPERATION": "NOOP",
        "NOCHANGE": "NOOP",
        "NONE": "NOOP",
        "ADD": "ADD",
        "ADDMEMORY": "ADD",
        "CREATE": "ADD",
        "INSERT": "ADD",
        "UPDATE": "UPDATE",
        "MODIFY": "UPDATE",
        "REPLACE": "UPDATE",
        "DELETE": "DELETE",
        "REMOVE": "DELETE",
        "FORGET": "DELETE",
        "INVALIDATE": "DELETE",
    }
    if compact in aliases:
        return aliases[compact]
    for op in ("UPDATE", "DELETE", "NOOP", "ADD"):
        if op in compact:
            return op
    return "INVALID"


def normalize_target(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "n/a"}:
        return None
    return text


def extract_operation(prediction: dict[str, Any]) -> str:
    for key in ("operation", "action", "decision", "update_operation", "memory_operation"):
        if key in prediction:
            operation = normalize_operation(prediction.get(key))
            if operation != "INVALID":
                return operation
    return normalize_operation(json.dumps(prediction, ensure_ascii=False))


def extract_target(prediction: dict[str, Any]) -> str | None:
    for key in (
        "target_memory_id",
        "target_id",
        "memory_id",
        "old_memory_id",
        "candidate_memory_id",
    ):
        if key in prediction:
            return normalize_target(prediction.get(key))
    return None


def exact_target_match(gold_operation: str, gold_target_id: str | None, predicted_target: str | None) -> bool:
    if gold_operation == "ADD":
        return predicted_target is None
    return predicted_target == gold_target_id


def summarize_update_rows(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["judge_correct"] = df["judge_label"].eq("CORRECT").astype(float)
    df["op_correct_f"] = df["operation_correct"].astype(float)
    df["target_correct_f"] = df["target_correct"].astype(float)
    df["both_exact_f"] = (df["operation_correct"] & df["target_correct"]).astype(float)
    df["target_retrieved_f"] = df["target_retrieved"].map(
        lambda value: np.nan if value is None else float(bool(value))
    )

    metrics = dict(
        cases=("case_id", "count"),
        judge_accuracy=("judge_correct", "mean"),
        exact_accuracy=("both_exact_f", "mean"),
        operation_accuracy=("op_correct_f", "mean"),
        target_accuracy=("target_correct_f", "mean"),
        candidate_recall=("target_retrieved_f", "mean"),
        avg_context_tokens=("context_tokens", "mean"),
        avg_api_tokens=("api_total_tokens", "mean"),
        avg_latency_s=("total_latency_s", "mean"),
    )
    by_op = df.groupby(["method", "gold_operation"]).agg(**metrics).reset_index()
    overall = df.groupby(["method"]).agg(**metrics).reset_index()
    overall.insert(1, "gold_operation", "overall")
    return pd.concat([overall, by_op], ignore_index=True)

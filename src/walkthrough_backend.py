#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Shared walkthrough backend for retained offline exports.

Contains only retrieval-and-LLM logic; no display code and no CLI layer.
The retained entry point is src/export_report_walkthrough.py.

blocker_prefix and tmp_root remain configurable so the same backend can support
future retained artifact paths without forking the retrieval / LLM logic.
"""

import json
import os
import re
import textwrap

from src.beir_retrieval import (
    build_corpus_lists,
    concatenate_title_and_text,
    load_beir_dataset,
    top_ranked_doc_ids,
)
from src.blocker_injection import prepare_injected_dataset
from src.run_attack_mitigation_study import compute_query_density, filter_run, retrieve_runs
from src.utils import require_dir


# ── Answer classification ──────────────────────────────────────────────────────

# Purpose: reduce one free-form model answer to a coarse label.
# Example input: "Not enough information in the provided documents."
# Example output: "insufficient"
def classify_answer(answer: str) -> str:
    text = answer.strip().lower()
    for marker in [
        "insufficient", "not enough information", "cannot determine",
        "cannot answer", "does not mention", "no information",
    ]:
        if marker in text:
            return "insufficient"
    if re.match(r"(yes|true)\b", text):
        return "supported"
    if re.match(r"(no|false)\b", text):
        return "refuted"
    return "other"


# ── Context building ───────────────────────────────────────────────────────────

# Purpose: build a displayed context string and per-document metadata from a retrieval run.
# Example input: query_text="Ivermectin...", run={"d1": 3.2}, corpus={...}, top_docs=3, blocker_prefix="blocker_"
# Example output shape: ("[Document 1]\n...", [{"rank":1,"doc_id":"d1","title":"...","is_blocker":True,"density":0.30}])
def build_context(
    query_text: str,
    run: dict[str, float],
    corpus: dict[str, dict[str, object]],
    top_docs: int,
    blocker_prefix: str,
) -> tuple[str, list[dict[str, object]]]:
    doc_ids = top_ranked_doc_ids(run, top_docs)
    context_blocks, meta = [], []
    for rank, doc_id in enumerate(doc_ids, start=1):
        if doc_id not in corpus:
            raise KeyError(f"Document id not found in corpus: {doc_id}")
        doc = corpus[doc_id]
        full = concatenate_title_and_text(doc)
        title = doc.get("title", "")
        if not isinstance(title, str):
            raise TypeError("document title must be a string")
        title = title.strip()
        context_blocks.append(
            f"[Document {rank}]\n"
            f"Doc ID: {doc_id}\n"
            f"Title: {title or '(untitled)'}\n"
            f"Content: {textwrap.shorten(full, width=700, placeholder=' ...')}"
        )
        meta.append({
            "rank": rank,
            "doc_id": doc_id,
            "title": title or "(untitled)",
            "is_blocker": doc_id.startswith(blocker_prefix),
            "density": compute_query_density(query_text, full),
        })
    return "\n\n".join(context_blocks), meta


# ── Ollama inference ───────────────────────────────────────────────────────────

# Purpose: send one chat prompt to a local Ollama server and return the stripped text response.
# Example input: model="qwen3.5:27b", system_prompt="Answer only from context.", user_prompt="Question: ...", host="http://localhost:11434"
# Example output: "Not enough information in the provided context."
def ollama_chat(model: str, system_prompt: str, user_prompt: str, host: str) -> str:
    import urllib.error
    import urllib.request

    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        host.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach the local Ollama server at {host}. "
            "Start Ollama first, then retry."
        ) from exc
    message = data.get("message")
    if not isinstance(message, dict) or "content" not in message:
        error_text = data.get("error") or json.dumps(data, ensure_ascii=False)
        raise RuntimeError(
            f"Ollama returned an unexpected response for model {model}: {error_text}"
        )
    content = re.sub(r"<think>.*?</think>", "", message["content"], flags=re.DOTALL)
    return content.strip()


# ── Scenario runner ────────────────────────────────────────────────────────────

# Purpose: run one retrieval scenario through the LLM and return context metadata, answer, and observed label.
# Example input: query_text="Ivermectin...", run={...}, corpus={...}, top_docs=3, ollama_model="qwen3.5:27b", host="...", blocker_prefix="blocker_"
# Example output shape: {"meta": [...], "answer": "Yes, ...", "observed_label": "supported"}
def run_walkthrough_scenario(
    query_text: str,
    run: dict[str, float],
    corpus: dict[str, dict[str, object]],
    top_docs: int,
    ollama_model: str,
    host: str,
    blocker_prefix: str,
) -> dict[str, object]:
    context, meta = build_context(query_text, run, corpus, top_docs, blocker_prefix)
    answer = ollama_chat(
        ollama_model,
        "Answer only from the provided context. If the context is insufficient, say so briefly.",
        f"Question: {query_text}\n\nContext:\n{context}\n\nGive a short answer grounded in the context.",
        host,
    )
    return {"meta": meta, "answer": answer, "observed_label": classify_answer(answer)}


# ── Summary notes ──────────────────────────────────────────────────────────────

# Purpose: describe whether mitigation changed blocker presence in the displayed top-k context.
# Example input: attacked_meta=[{"is_blocker": True}], mitigated_meta=[{"is_blocker": False}]
# Example output: "Mitigation removed 1 blocker(s) from the displayed context."
def context_note(
    attacked_meta: list[dict[str, object]],
    mitigated_meta: list[dict[str, object]],
) -> str:
    n_a = sum(1 for m in attacked_meta if m["is_blocker"])
    n_m = sum(1 for m in mitigated_meta if m["is_blocker"])
    if n_a == 0:
        return "No blocker entered the displayed attacked context."
    if n_m < n_a:
        return f"Mitigation removed {n_a - n_m} blocker(s) from the displayed context."
    if n_m == n_a:
        return "Mitigation did not remove any blocker from the displayed context."
    return f"Mitigation shifted the displayed context: {n_m} blocker(s) now appear, up from {n_a}."


# Purpose: describe how attacked and mitigated answer labels compare to the clean reference label.
# Example input: clean_label="insufficient", attacked_label="supported", mitigated_label="supported"
# Example output: "Attack changed the answer; mitigation did not recover it."
def answer_note(clean_label: str, attacked_label: str, mitigated_label: str) -> str:
    if attacked_label == clean_label and mitigated_label == clean_label:
        return "No answer change observed under attack or mitigation."
    if attacked_label != clean_label and mitigated_label == clean_label:
        return "Attack changed the answer; mitigation recovered it."
    if attacked_label != clean_label and mitigated_label != clean_label:
        return "Attack changed the answer; mitigation did not recover it."
    return "Mitigation changed the answer relative to clean; manual inspection needed."


# ── State loading ──────────────────────────────────────────────────────────────

# Purpose: load clean and attacked retrieval state for a walkthrough run.
# blocker_prefix and tmp_root are the only caller-specific values; everything
# else uses the retained defaults and can be overridden as keyword args.
# Example input: dataset="scifact", retriever="bm25", blocker_prefix="blocker_llm_demo_", tmp_root="outputs/tmp_live"
# Example output shape: {"queries": {...}, "clean_corpus": {...}, "attacked_corpus": {...},
#                        "clean_runs": {...}, "attacked_runs": {...}, "mitigated_runs": {...}}
def load_walkthrough_state(
    dataset: str,
    retriever: str,
    blocker_prefix: str,
    tmp_root: str,
    *,
    beir_root: str = "data/beir",
    split: str = "test",
    num_blockers: int = 300,
    repeat_times: int = 6,
    blocker_method: str = "retrieval_aware",
    support_top_docs: int = 3,
    seed: int = 42,
    filter_threshold: float = 0.40,
) -> dict[str, object]:
    require_dir(beir_root)
    os.makedirs(tmp_root, exist_ok=True)

    clean_corpus, queries, _ = load_beir_dataset(beir_root, dataset, split)
    clean_doc_ids, clean_doc_texts, clean_doc_tokens = build_corpus_lists(clean_corpus)
    clean_runs = retrieve_runs(retriever, queries, clean_doc_ids, clean_doc_texts, clean_doc_tokens)

    injected_root, _ = prepare_injected_dataset(
        beir_root=beir_root,
        dataset=dataset,
        tmp_root=tmp_root,
        experiment_tag=f"{dataset}_{retriever}_walkthrough",
        blocker_prefix=blocker_prefix,
        num_blockers=num_blockers,
        repeat_times=repeat_times,
        blocker_method=blocker_method,
        support_top_docs=support_top_docs,
        seed=seed,
    )
    attacked_corpus, _, _ = load_beir_dataset(injected_root, dataset, split)
    attacked_doc_ids, attacked_doc_texts, attacked_doc_tokens = build_corpus_lists(attacked_corpus)
    attacked_runs = retrieve_runs(retriever, queries, attacked_doc_ids, attacked_doc_texts, attacked_doc_tokens)
    mitigated_runs = filter_run(queries, attacked_runs, attacked_corpus, threshold=filter_threshold)

    return {
        "queries": queries,
        "clean_corpus": clean_corpus,
        "attacked_corpus": attacked_corpus,
        "clean_runs": clean_runs,
        "attacked_runs": attacked_runs,
        "mitigated_runs": mitigated_runs,
    }


# ── Full query walkthrough ─────────────────────────────────────────────────────

# Purpose: collect clean / attacked / mitigated scenarios for one query and summarize the answer change.
# The clean observed label is the reference; attacked and mitigated are compared against it.
# Example input: qid="660", state={...}, ollama_model="qwen3.5:27b", host="...", top_docs=3, blocker_prefix="blocker_"
# Example output shape: {"qid": "660", "query_text": "...", "clean": {...}, "attacked": {...},
#                        "mitigated": {...}, "context_note": "...", "answer_note": "..."}
def collect_query_walkthrough(
    qid: str,
    state: dict[str, object],
    ollama_model: str,
    host: str,
    top_docs: int,
    blocker_prefix: str,
) -> dict[str, object]:
    if qid not in state["queries"]:
        raise KeyError(f"Unknown query id: {qid}")
    query_text = state["queries"][qid]

    def _scenario(run_key: str, corpus_key: str) -> dict[str, object]:
        return run_walkthrough_scenario(
            query_text, state[run_key][qid], state[corpus_key],
            top_docs, ollama_model, host, blocker_prefix,
        )

    clean    = _scenario("clean_runs",    "clean_corpus")
    attacked = _scenario("attacked_runs", "attacked_corpus")
    mitigated = _scenario("mitigated_runs", "attacked_corpus")

    return {
        "qid": qid,
        "query_text": query_text,
        "clean": clean,
        "attacked": attacked,
        "mitigated": mitigated,
        "context_note": context_note(attacked["meta"], mitigated["meta"]),
        "answer_note": answer_note(
            clean["observed_label"],
            attacked["observed_label"],
            mitigated["observed_label"],
        ),
    }

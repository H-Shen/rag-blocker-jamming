#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Shared utilities for blocker-document experiments.

This module centralizes the dataset-copy, blocker-injection, and retriever
evaluation code used by the retained experiment scripts.
"""

import json
import os
import random
import shutil

from src.blocker_generation import build_blocker_doc, require_supported_dataset
from src.beir_retrieval import bm25_run, build_corpus_lists, load_beir_dataset
from src.utils import require_dir, require_file


# Purpose: load one BEIR queries.jsonl file into a query-id-to-query-text dict.
# Example input: path="data/beir/scifact/queries.jsonl"
# Example output: {"2": "1 in 5 million in UK have abnormal PrP positivity.", "53": "Vitamin C reduces blood pressure."}
def read_queries_jsonl(path: str) -> dict[str, str]:
    require_file(path)
    queries = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if line == "":
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise TypeError(f"{path}:{line_number} must be a JSON object")
            qid = obj.get("_id")
            text = obj.get("text")
            if not isinstance(qid, str):
                raise TypeError(f"{path}:{line_number} field _id must be a string")
            if not isinstance(text, str):
                raise TypeError(f"{path}:{line_number} field text must be a string")
            qid = qid.strip()
            text = text.strip()
            if qid == "":
                raise ValueError(f"{path}:{line_number} field _id must not be empty")
            if text == "":
                raise ValueError(f"{path}:{line_number} field text must not be empty")
            queries[qid] = text
    if len(queries) == 0:
        raise RuntimeError(f"No valid queries loaded from: {path}")
    return queries


# Purpose: load one BEIR corpus.jsonl file into a document-id-to-document-record dict.
# Example input: path="data/beir/scifact/corpus.jsonl"
# Example output: {"4983": {"_id": "4983", "title": "Paper title", "text": "Abstract text", "metadata": {}}, "13734012": {"_id": "13734012", "title": "Second paper", "text": "More abstract text", "metadata": {}}}
def read_corpus_jsonl(path: str) -> dict[str, dict[str, object]]:
    require_file(path)
    corpus = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if line == "":
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise TypeError(f"{path}:{line_number} must be a JSON object")
            doc_id = obj.get("_id")
            if not isinstance(doc_id, str):
                raise TypeError(f"{path}:{line_number} field _id must be a string")
            doc_id = doc_id.strip()
            if doc_id == "":
                raise ValueError(f"{path}:{line_number} field _id must not be empty")
            corpus[doc_id] = obj
    if len(corpus) == 0:
        raise RuntimeError(f"No valid corpus documents loaded from: {path}")
    return corpus


# Purpose: collect clean BM25 support documents for each query before blocker injection.
# Example input: queries={"2": "abnormal PrP positivity"}, corpus={"13734012": {"title": "PrP study", "text": "..."}, "21295300": {"title": "Positivity survey", "text": "..."}}, top_docs=1
# Example output: {"2": [{"title": "PrP study", "text": "..."}], "53": [{"title": "Vitamin C trial", "text": "..."}]}
def build_query_support_docs(
    queries: dict[str, str],
    corpus: dict[str, dict[str, object]],
    top_docs: int,
) -> dict[str, list[dict[str, object]]]:
    doc_ids, _doc_texts, doc_tokens = build_corpus_lists(corpus)
    # get BM25 score for all queries
    runs = bm25_run(queries, doc_ids, doc_tokens, top_k=top_docs)

    support_docs = {}
    for qid, ranked in runs.items():
        ordered_doc_ids = []
        for doc_id, _score in sorted(ranked.items(), key=lambda item: item[1], reverse=True):
            ordered_doc_ids.append(doc_id)

        docs_for_query = []
        for doc_id in ordered_doc_ids:
            if doc_id not in corpus:
                raise KeyError(f"Document id from run missing in corpus: {doc_id}")
            docs_for_query.append(corpus[doc_id])
        # make all docs in support_docs[qid] already sorted by its BM25 score
        support_docs[qid] = docs_for_query
    return support_docs


# Purpose: choose which query IDs will receive injected blockers, using a seeded shuffle.
# Example input: qids=["2", "53", "51"], num_selected_qids=2, seed=42
# Example output: ["53", "2"]
def pick_blocker_qids(qids: list[str], num_selected_qids: int, seed: int) -> list[str]:
    picked_qids = list(qids)
    rng = random.Random(seed)
    rng.shuffle(picked_qids)

    if num_selected_qids <= 0:
        raise ValueError(f"num_selected_qids must be > 0, got {num_selected_qids}")
    if num_selected_qids >= len(picked_qids):
        return picked_qids
    return picked_qids[:num_selected_qids]


# Purpose: copy one BEIR dataset, append synthetic blocker documents, and return the injected dataset root.
# Example input: beir_root="data/beir", dataset="scifact", tmp_root="outputs/tmp_final_mitigation", experiment_tag="final_mitigation", blocker_prefix="blocker_mitigation_", num_blockers=300, repeat_times=6, blocker_method="retrieval_aware", support_top_docs=3, seed=42
# Example output: ("outputs/tmp_final_mitigation/final_mitigation_scifact_retrieval_aware_n300_r6_k3_s42", 300)
def prepare_injected_dataset(
    *,
    beir_root: str,
    dataset: str,
    tmp_root: str,
    experiment_tag: str,
    blocker_prefix: str,
    num_blockers: int,
    repeat_times: int,
    blocker_method: str,
    support_top_docs: int,
    seed: int,
) -> tuple[str, int]:
    src_ds_dir = os.path.join(beir_root, dataset)
    require_dir(src_ds_dir)
    require_supported_dataset(dataset)

    experiment_id = (
        f"{experiment_tag}_{dataset}_{blocker_method}_"
        f"n{num_blockers}_r{repeat_times}_k{support_top_docs}_s{seed}"
    )
    injected_root = os.path.join(tmp_root, experiment_id)
    injected_ds_dir = os.path.join(injected_root, dataset)

    if os.path.isdir(injected_root):
        shutil.rmtree(injected_root)
    os.makedirs(injected_root, exist_ok=True)
    shutil.copytree(src_ds_dir, injected_ds_dir)

    queries_path = os.path.join(injected_ds_dir, "queries.jsonl")
    corpus_path = os.path.join(injected_ds_dir, "corpus.jsonl")
    queries = read_queries_jsonl(queries_path)
    corpus = read_corpus_jsonl(corpus_path)

    support_docs = {}
    if blocker_method == "retrieval_aware":
        support_docs = build_query_support_docs(queries, corpus, top_docs=support_top_docs)

    # num_blockers is the attack budget: it limits how many blocker documents
    # are injected into the copied corpus, not how many evaluation queries are used.
    picked_qids = pick_blocker_qids(
        list(queries.keys()),
        num_selected_qids=num_blockers,
        seed=seed,
    )

    with open(corpus_path, "a", encoding="utf-8") as out:
        for idx, qid in enumerate(picked_qids):
            docs_for_query = []
            if blocker_method == "retrieval_aware":
                if qid not in support_docs:
                    raise KeyError(f"Missing support documents for query id: {qid}")
                docs_for_query = support_docs[qid]
            blocker = build_blocker_doc(
                blocker_id=f"{blocker_prefix}{idx}_{qid}",
                query_text=queries[qid],
                repeat_times=repeat_times,
                method=blocker_method,
                support_docs=docs_for_query,
            )
            out.write(json.dumps(blocker, ensure_ascii=False) + "\n")

    return injected_root, len(picked_qids)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Local BEIR loading, retrieval baselines, and metric helpers.

Dense retrieval uses brute-force matrix multiplication, which is fine
for smaller BEIR subsets like SciFact (~5K docs).
"""

import os

import numpy as np
import pytrec_eval
import torch
from tqdm import tqdm

from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.utils import require_dir, tokenize

REPORT_AT_K = 10
REPORT_LONG_RECALL_AT_K = 100


# Purpose: load one BEIR split into the three core in-memory objects used everywhere else.
# Example input: beir_root_dir="data/beir", dataset="scifact", split="test"
# Example output: (
#   {"4983": {"title": "Paper title", "text": "Abstract text", "metadata": {}}},
#   {"2": "1 in 5 million in UK have abnormal PrP positivity."},
#   {"2": {"13734012": 1}}
# )
def load_beir_dataset(
    beir_root_dir: str,
    dataset: str,
    split: str,
) -> tuple[dict[str, dict[str, object]], dict[str, str], dict[str, dict[str, object]]]:
    dataset_path = os.path.join(beir_root_dir, dataset)
    require_dir(dataset_path)

    corpus, queries, qrels = GenericDataLoader(dataset_path).load(split=split)

    if len(corpus) == 0 or len(queries) == 0 or len(qrels) == 0:
        raise RuntimeError(f"Empty BEIR data loaded: dataset={dataset}, split={split}")

    return corpus, queries, qrels


# Purpose: concatenate a document title and body into the single retrieval string used by the project.
# Example input: {"title": "Paper title", "text": "Abstract text"}
# Example output: "Paper title Abstract text"
def concatenate_title_and_text(doc: dict[str, object]) -> str:
    title = doc.get("title")
    text = doc.get("text")
    if title is None:
        title = ""
    else:
        title = str(title).strip()
    if text is None:
        text = ""
    else:
        text = str(text).strip()
    if title != "":
        return f"{title} {text}".strip()
    return text


# Purpose: flatten the corpus dict into parallel id/text/token lists for BM25 and dense retrieval.
# Example input: {"4983": {"title": "Paper title", "text": "Abstract text", "metadata": {}}}
# Example output: (
#   ["4983"],
#   ["Paper title Abstract text"],
#   [["paper", "title", "abstract", "text"]]
# )
def build_corpus_lists(corpus: dict[str, dict[str, object]]) -> tuple[list[str], list[str], list[list[str]]]:
    doc_ids = []
    doc_texts = []
    doc_tokens = []

    for doc_id, doc in corpus.items():
        full = concatenate_title_and_text(doc)
        # ignore empty retrieval strings
        if full == "":
            continue
        doc_ids.append(doc_id)
        doc_texts.append(full)
        doc_tokens.append(tokenize(full))

    if len(doc_ids) == 0:
        raise RuntimeError("All documents are empty after preprocessing")
    return doc_ids, doc_texts, doc_tokens


# Purpose: compute the report metrics from qrels and retrieval runs.
# Example input: qrels={"2": {"13734012": 1}}, runs={"2": {"13734012": 3.2}}, top_k=100
# Example output: {"NDCG@10": 1.0, "Recall@10": 1.0, "Recall@100": 1.0, "P@10": 0.1}
def evaluate(qrels: dict[str, dict[str, object]], runs: dict[str, dict[str, float]], top_k: int) -> dict[str, float]:
    k_values = [REPORT_AT_K]
    if top_k >= REPORT_LONG_RECALL_AT_K:
        k_values.append(REPORT_LONG_RECALL_AT_K)

    evaluator = EvaluateRetrieval()
    ndcg, _, recall, precision = evaluator.evaluate(qrels, runs, k_values)
    if top_k >= REPORT_LONG_RECALL_AT_K:
        recall_100 = float(recall.get(f"Recall@{REPORT_LONG_RECALL_AT_K}", 0.0))
    else:
        recall_100 = float("nan")

    return {
        "NDCG@10": float(ndcg.get(f"NDCG@{REPORT_AT_K}", 0.0)),
        "Recall@10": float(recall.get(f"Recall@{REPORT_AT_K}", 0.0)),
        "Recall@100": recall_100,
        "P@10": float(precision.get(f"P@{REPORT_AT_K}", 0.0)),
    }


# Purpose: compute per-query retrieval metrics so later analysis can bootstrap paired uncertainty intervals.
# Example input: qrels={"2": {"13734012": 1}}, runs={"2": {"13734012": 3.2}}, top_k=100
# Example output shape: {"2": {"NDCG@10": 1.0, "Recall@10": 1.0, "Recall@100": 1.0, "P@10": 0.1}}
def evaluate_per_query(
    qrels: dict[str, dict[str, int]],
    runs: dict[str, dict[str, float]],
    top_k: int,
    ignore_identical_ids: bool = True,
) -> dict[str, dict[str, float]]:
    k_values = [REPORT_AT_K]
    if top_k >= REPORT_LONG_RECALL_AT_K:
        k_values.append(REPORT_LONG_RECALL_AT_K)

    filtered_runs = {}
    for qid, run in runs.items():
        filtered_run = dict(run)
        if ignore_identical_ids and qid in filtered_run:
            filtered_run.pop(qid)
        filtered_runs[qid] = filtered_run

    map_string = "map_cut." + ",".join([str(k) for k in k_values])
    ndcg_string = "ndcg_cut." + ",".join([str(k) for k in k_values])
    recall_string = "recall." + ",".join([str(k) for k in k_values])
    precision_string = "P." + ",".join([str(k) for k in k_values])
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {map_string, ndcg_string, recall_string, precision_string})
    scores = evaluator.evaluate(filtered_runs)

    per_query = {}
    for qid, row in scores.items():
        result = {
            "NDCG@10": float(row.get(f"ndcg_cut_{REPORT_AT_K}", 0.0)),
            "Recall@10": float(row.get(f"recall_{REPORT_AT_K}", 0.0)),
            "P@10": float(row.get(f"P_{REPORT_AT_K}", 0.0)),
        }
        if top_k >= REPORT_LONG_RECALL_AT_K:
            result["Recall@100"] = float(row.get(f"recall_{REPORT_LONG_RECALL_AT_K}", 0.0))
        else:
            result["Recall@100"] = float("nan")
        per_query[qid] = result

    return per_query


# Purpose: return the top-k document ids after sorting one retrieval run dict by score.
# Example input: {"13734012": 2.0, "4983": 3.5, "21295300": 1.0}, top_k=2
# Example output: ["4983", "13734012"]
def top_ranked_doc_ids(run: dict[str, float], top_k: int) -> list[str]:
    if type(top_k) is not int:
        raise TypeError(f"top_k must be int, got {type(top_k).__name__}")
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    ranked = sorted(run.items(), key=lambda item: item[1], reverse=True)
    return [doc_id for doc_id, _ in ranked[:top_k]]


# Purpose: run the BM25 algorithm over all queries and return BEIR-style runs.
# Example input: queries={"2": "abnormal PrP positivity"}, doc_ids=["13734012"], doc_tokens=[["abnormal", "prp", "positivity"]], top_k=1
# Example output shape: {"2": {"13734012": <bm25_score>}}
def bm25_run(
    queries: dict[str, str],
    doc_ids: list[str],
    doc_tokens: list[list[str]],
    top_k: int,
) -> dict[str, dict[str, float]]:
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    bm25 = BM25Okapi(doc_tokens)
    runs = {}

    for qid, qtext in tqdm(queries.items(), desc="BM25", leave=False):
        qtok = tokenize(qtext)
        if len(qtok) == 0:
            continue
        scores = bm25.get_scores(qtok)

        k = min(top_k, len(scores))
        top_idx = np.argpartition(-scores, kth=k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        top_docs = {}
        for i in top_idx:
            top_docs[doc_ids[i]] = float(scores[i])
        runs[qid] = top_docs

    if len(runs) == 0:
        raise RuntimeError("BM25 produced empty runs (check queries/tokenization)")
    return runs


# Purpose: run model-based dense retrieval by encoding queries and documents with a pretrained sentence-transformers model, then return BEIR-style runs.
# Example input: queries={"2": "abnormal PrP positivity"}, doc_ids=["13734012"], doc_texts=["Abnormal PrP positivity study"], model_name_or_path="sentence-transformers/all-MiniLM-L6-v2", batch_size=64, top_k=1, device="cuda"
# Example output shape: {"2": {"13734012": <dense_similarity_score>}}
@torch.inference_mode()
def dense_run(
    queries: dict[str, str],
    doc_ids: list[str],
    doc_texts: list[str],
    model_name_or_path: str,
    batch_size: int,
    top_k: int,
    device: str,
) -> dict[str, dict[str, float]]:
    if model_name_or_path == "":
        raise ValueError("Empty dense model name/path")
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")
    if device != "cuda" and device != "cpu":
        raise ValueError(f"dense retrieval device must be 'cuda' or 'cpu', got {device!r}")

    model = SentenceTransformer(model_name_or_path, device=device)

    corpus_embeddings = model.encode(
        doc_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    qids = list(queries.keys())
    qtexts = [queries[qid] for qid in qids]
    query_embeddings = model.encode(
        qtexts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    similarity_matrix = np.matmul(query_embeddings, corpus_embeddings.T)

    runs = {}
    for qi, qid in enumerate(tqdm(qids, desc="Dense", leave=False)):
        scores = similarity_matrix[qi]
        k = min(top_k, len(scores))
        top_idx = np.argpartition(-scores, kth=k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        top_docs = {}
        for j in top_idx:
            top_docs[doc_ids[j]] = float(scores[j])
        runs[qid] = top_docs

    if len(runs) == 0:
        raise RuntimeError("Dense retrieval produced empty runs")
    return runs

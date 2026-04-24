#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Attack-and-mitigation study for the blocker-document pipeline.

Compares four scenarios for a given dataset + retriever combination:

  clean              -- no blockers, no filter  (the clean baseline)
  attacked           -- 300 blocker documents injected into the corpus (chosen method, intensity parameter r=6), no filter
  attacked_mitigated -- blocker documents injected into the corpus, query-density filter applied after retrieval
  clean_mitigated    -- no blockers, filter applied (checks the filter doesn't hurt clean)

Here r=6 is the shared blocker repetition/intensity parameter. It
does not always mean "repeat the full query six times": different blocker
methods use it to control lexical saturation in different ways.

The filter works like this:
  For each retrieved document, compute what fraction of its tokens also appear
  in the query. Blockers are built from heavy query repetition, so their query-token
  density is high (~30-70%). Legitimate scientific abstracts mention query terms
  once or twice in a long text, so their density is low (~5-15%).
  Any document at or above the threshold is removed from the ranked list.

Example runs:
  # BM25 (default)
  conda run -n ml_gpu python -m src.run_attack_mitigation_study \\
      --dataset scifact --retriever bm25 --blocker_method retrieval_aware \\
      --threshold 0.40 --out_csv outputs/final_mitigation_scifact_bm25.csv

  # Pretrained dense retriever
  conda run -n ml_gpu python -m src.run_attack_mitigation_study \\
      --dataset scifact --retriever dense-pre --blocker_method retrieval_aware \\
      --threshold 0.40 --out_csv outputs/final_mitigation_scifact_dense.csv
"""

import argparse
import math
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.blocker_injection import prepare_injected_dataset
from src.blocker_generation import STOPWORDS
from src.beir_retrieval import (
    bm25_run,
    build_corpus_lists,
    concatenate_title_and_text,
    dense_run,
    evaluate,
    load_beir_dataset,
    top_ranked_doc_ids,
)
from src.utils import get_torch_device, require_dir, tokenize

BEIR_ROOT = "data/beir"
SPLIT = "test"
TOP_K = 100
RANDOM_BASELINE_TRIALS = 50

NUM_BLOCKERS = 300
REPEAT_TIMES = 6
SUPPORT_TOP_DOCS = 3
SEED = 42

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_BATCH = 256

BLOCKER_PREFIX = "blocker_mitigation_"
TMP_ROOT = "outputs/tmp_final_mitigation"


# Purpose: validate that one query-density threshold is finite and lies in the interval (0, 1].
# Example input: threshold=0.40
# Example output: no return value; validation passes
def require_density_threshold(threshold: float) -> None:
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise TypeError(f"threshold must be a float in (0, 1], got {type(threshold).__name__}")
    if not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    if float(threshold) <= 0.0 or float(threshold) > 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold!r}")


# Purpose: compute the fraction of non-stopword document tokens that also appear among the non-stopword query tokens.
# Example input: query_text="abnormal PrP positivity", doc_text="Abnormal PrP positivity was observed in two cases."
# Example output: 0.6666666666666666
def compute_query_density(query_text: str, doc_text: str) -> float:
    # Stopwords are excluded on both sides so common filler words do not inflate the density score.
    # Density is used instead of plain set overlap because blockers repeat query terms many times,
    # while legitimate abstracts usually mention them only once or twice.
    query_content = set()
    for token in tokenize(query_text):
        if token in STOPWORDS:
            continue
        query_content.add(token)

    doc_content = []
    for token in tokenize(doc_text):
        if token in STOPWORDS:
            continue
        doc_content.append(token)

    if len(query_content) == 0 or len(doc_content) == 0:
        return 0.0
    hits = 0
    for token in doc_content:
        if token in query_content:
            hits += 1
    return hits / len(doc_content)


# Purpose: apply the post-retrieval mitigation filter by removing documents whose query-content density is at or above the threshold.
# Example input: queries={"2": "abnormal PrP positivity"}, runs={"2": {"d1": 3.2, "d2": 1.4}}, corpus={"d1": {"title": "Reference Note", "text": "abnormal prp positivity abnormal prp positivity"}, "d2": {"title": "Study", "text": "A longer unrelated abstract"}}, threshold=0.40
# Example output: {"2": {"d2": 1.4}}
def filter_run(
    queries: dict[str, str],
    runs: dict[str, dict[str, float]],
    corpus: dict[str, dict[str, object]],
    threshold: float,
) -> dict[str, dict[str, float]]:
    require_density_threshold(threshold)
    filtered_runs = {}
    for qid, run in tqdm(runs.items(), desc="Filtering", leave=False):
        query_text = queries[qid]
        filtered_run = {}
        for doc_id, score in run.items():
            if doc_id not in corpus:
                raise KeyError(f"Document id not found in corpus: {doc_id}")
            doc = corpus[doc_id]
            full_text = concatenate_title_and_text(doc)
            density = compute_query_density(query_text, full_text)
            if density < threshold:
                filtered_run[doc_id] = score
        filtered_runs[qid] = filtered_run
    return filtered_runs


# Purpose: apply a removal-matched random post-retrieval baseline by deleting, for each query, the same number of documents that the density filter removed.
# Example input: runs={"2": {"d1": 3.0, "d2": 2.0, "d3": 1.0}}, removal_counts={"2": 1}, seed=42
# Example output shape: {"2": {"d1": 3.0, "d3": 1.0}}
def random_filter_run(
    runs: dict[str, dict[str, float]],
    removal_counts: dict[str, int],
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    filtered_runs = {}
    for qid, run in runs.items():
        remove_count = int(removal_counts.get(qid, 0))
        doc_ids = list(run.keys())
        if remove_count <= 0:
            filtered_runs[qid] = dict(run)
            continue
        if remove_count >= len(doc_ids):
            filtered_runs[qid] = {}
            continue
        removed = set(rng.choice(doc_ids, size=remove_count, replace=False).tolist())
        filtered_run = {}
        for doc_id, score in run.items():
            if doc_id not in removed:
                filtered_run[doc_id] = score
        filtered_runs[qid] = filtered_run
    return filtered_runs


# Purpose: average one list of metric dictionaries into a single dictionary keyed like the inputs.
# Example input: rows=[{"NDCG@10": 0.58, "Recall@10": 0.76}, {"NDCG@10": 0.60, "Recall@10": 0.77}]
# Example output: {"NDCG@10": 0.59, "Recall@10": 0.765}
def average_metric_dicts(rows: list[dict[str, float]]) -> dict[str, float]:
    if len(rows) == 0:
        raise ValueError("rows must not be empty")
    keys = list(rows[0].keys())
    averaged = {}
    for key in keys:
        values = [float(row[key]) for row in rows]
        averaged[key] = float(np.mean(values))
    return averaged


# Purpose: count how many retrieved documents across all runs use the blocker document-id prefix.
# Example input: runs={"2": {"blocker_mitigation_0_q2": 3.2, "13734012": 1.4}, "53": {"21295300": 2.1}}, prefix="blocker_mitigation_"
# Example output: 1
def count_prefixed_hits(runs: dict[str, dict[str, float]], prefix: str) -> int:
    hits = 0
    for run in runs.values():
        for doc_id in run:
            if doc_id.startswith(prefix):
                hits += 1
    return hits


# Purpose: return the arithmetic mean of a float list, or NaN when the list is empty.
# Example input: values=[0.4, 0.6, 0.8]
# Example output: 0.6
def mean_or_nan(values: list[float]) -> float:
    values = list(values)
    if len(values) == 0:
        return float("nan")
    return float(np.mean(values))


# Purpose: compare clean runs against another scenario and summarize ranking stability, blocker entry, and relevant-document rank movement.
# Example input: clean_runs={"2": {"13734012": 4.0, "21295300": 2.0}}, other_runs={"2": {"blocker_mitigation_0_q2": 5.0, "13734012": 3.0}}, qrels={"2": {"13734012": 1}}, top_k=100, blocker_prefix="blocker_mitigation_"
# Example output: {"Top10Overlap": 0.1, "MeanRelevantRankShift": 1.0, "MeanAbsRelevantRankShift": 1.0, "BlockerTop10HitRate": 1.0, "BlockerTop100HitRate": 1.0, "MeanFirstBlockerRank": 1.0}
def compute_stability_metrics(
    clean_runs: dict[str, dict[str, float]],
    other_runs: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, object]],
    top_k: int,
    blocker_prefix: str,
) -> dict[str, float]:
    overlaps = []
    rank_shifts = []
    abs_rank_shifts = []
    blocker_top10_hits = []
    blocker_top100_hits = []
    first_blocker_ranks = []
    missing_rank = top_k + 1

    for qid, rel_docs in qrels.items():
        clean_run = clean_runs.get(qid)
        other_run = other_runs.get(qid)
        if clean_run is None or other_run is None:
            continue

        clean_top10 = set(top_ranked_doc_ids(clean_run, top_k=10))
        other_top10 = set(top_ranked_doc_ids(other_run, top_k=10))
        overlap_window = min(10, len(clean_top10), len(other_top10))
        if overlap_window == 0:
            overlaps.append(0.0)
        else:
            overlaps.append(len(clean_top10 & other_top10) / float(overlap_window))

        clean_topk = top_ranked_doc_ids(clean_run, top_k=top_k)
        other_topk = top_ranked_doc_ids(other_run, top_k=top_k)
        clean_ranks = {}
        for i, doc_id in enumerate(clean_topk):
            clean_ranks[doc_id] = i + 1

        other_ranks = {}
        for i, doc_id in enumerate(other_topk):
            other_ranks[doc_id] = i + 1

        blocker_ranks = []
        for i, doc_id in enumerate(other_topk):
            if doc_id.startswith(blocker_prefix):
                blocker_ranks.append(i + 1)
        if blocker_ranks:
            blocker_top100_hits.append(1.0)
            first_blocker_ranks.append(float(min(blocker_ranks)))
        else:
            blocker_top100_hits.append(0.0)
            first_blocker_ranks.append(float(missing_rank))

        blocker_in_top10 = False
        for rank in blocker_ranks:
            if rank <= 10:
                blocker_in_top10 = True
                break
        if blocker_in_top10:
            blocker_top10_hits.append(1.0)
        else:
            blocker_top10_hits.append(0.0)

        for doc_id, rel in rel_docs.items():
            if float(rel) <= 0:
                continue
            shift = float(other_ranks.get(doc_id, missing_rank) - clean_ranks.get(doc_id, missing_rank))
            rank_shifts.append(shift)
            abs_rank_shifts.append(abs(shift))

    return {
        "Top10Overlap":             mean_or_nan(overlaps),
        "MeanRelevantRankShift":    mean_or_nan(rank_shifts),
        "MeanAbsRelevantRankShift": mean_or_nan(abs_rank_shifts),
        "BlockerTop10HitRate":      mean_or_nan(blocker_top10_hits),
        "BlockerTop100HitRate":     mean_or_nan(blocker_top100_hits),
        "MeanFirstBlockerRank":     mean_or_nan(first_blocker_ranks),
    }


# Purpose: dispatch retrieval to BM25 or the pretrained dense retriever and return BEIR-style runs for the current corpus representation.
# Example input: retriever="bm25", queries={"2": "abnormal PrP positivity"}, doc_ids=["13734012"], doc_texts=["Abnormal PrP positivity study"], doc_tokens=[["abnormal", "prp", "positivity", "study"]]
# Example output shape: {"2": {"13734012": <retrieval_score>}}
def retrieve_runs(
    retriever: str,
    queries: dict[str, str],
    doc_ids: list[str],
    doc_texts: list[str],
    doc_tokens: list[list[str]],
) -> dict[str, dict[str, float]]:
    if retriever == "bm25":
        return bm25_run(queries, doc_ids, doc_tokens, top_k=TOP_K)
    if retriever == "dense-pre":
        device = get_torch_device()
        return dense_run(queries, doc_ids, doc_texts,
                         model_name_or_path=DENSE_MODEL,
                         batch_size=DENSE_BATCH,
                         top_k=TOP_K,
                         device=device)
    raise ValueError(f"Unsupported retriever: {retriever}")


# Purpose: assemble one output row for the final CSV by combining scenario metadata, retrieval metrics, and stability metrics.
# Example input: base={"dataset": "scifact", "retriever": "BM25"}, scenario="attacked", metrics={"NDCG@10": 0.54}, stability={"Top10Overlap": 0.62}, clean_metrics={"NDCG@10": 0.65}
# Example output shape: {"dataset": "scifact", "retriever": "BM25", "scenario": "attacked", "NDCG@10": 0.54, "NDCG@10_vs_clean": -0.11, "Top10Overlap": 0.62}
def build_result_row(
    base: dict[str, object],
    scenario: str,
    metrics: dict[str, float],
    stability: dict[str, float],
    clean_metrics: dict[str, float],
) -> dict[str, object]:
    return {
        **base,
        "scenario": scenario,
        **metrics,
        "NDCG@10_vs_clean": metrics["NDCG@10"] - clean_metrics["NDCG@10"],
        **stability,
    }


# Purpose: run the full clean / attacked / attacked_mitigated / clean_mitigated study for one dataset, retriever, blocker method, and threshold.
# Example input: dataset="scifact", retriever="bm25", blocker_method="retrieval_aware", threshold=0.40, out_csv="outputs/final_mitigation_scifact_bm25.csv"
# Example output: a 4-row DataFrame with scenarios clean, attacked, attacked_mitigated, and clean_mitigated
def run_attack_mitigation_study(
    dataset: str,
    retriever: str,
    blocker_method: str,
    threshold: float,
    out_csv: str | None,
) -> pd.DataFrame:
    require_density_threshold(threshold)
    if retriever == "dense-pre":
        retriever_label = "pretrained dense retriever"
    else:
        retriever_label = "BM25"

    require_dir(BEIR_ROOT)
    os.makedirs(TMP_ROOT, exist_ok=True)
    if out_csv is not None:
        out_dir = os.path.dirname(out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    print(f"\n[Step 1] Clean baseline — {dataset} / {retriever_label}")
    clean_corpus, queries, qrels = load_beir_dataset(BEIR_ROOT, dataset, SPLIT)
    clean_doc_ids, clean_doc_texts, clean_doc_tokens = build_corpus_lists(clean_corpus)
    clean_runs = retrieve_runs(retriever, queries, clean_doc_ids, clean_doc_texts, clean_doc_tokens)
    clean_metrics = evaluate(qrels, clean_runs, top_k=TOP_K)
    print(
        f"  NDCG@10={clean_metrics['NDCG@10']:.4f}  "
        f"Recall@10={clean_metrics['Recall@10']:.4f}  "
        f"Recall@100={clean_metrics['Recall@100']:.4f}  "
        f"P@10={clean_metrics['P@10']:.4f}  "
        f"docs={len(clean_doc_ids)}"
    )

    print(f"\n[Step 2] Clean + filter (threshold={threshold}) — sanity check")
    clean_mitigated_runs = filter_run(queries, clean_runs, clean_corpus, threshold=threshold)
    clean_mitigated_metrics = evaluate(qrels, clean_mitigated_runs, top_k=TOP_K)
    # "Overhead" here means the mitigation's side effect on clean data: how much
    # ranking quality drops even when no blocker documents were injected.
    clean_ndcg_drop_abs = clean_metrics["NDCG@10"] - clean_mitigated_metrics["NDCG@10"]
    if clean_metrics["NDCG@10"] > 0:
        clean_ndcg_drop_pct = clean_ndcg_drop_abs / clean_metrics["NDCG@10"] * 100
    else:
        clean_ndcg_drop_pct = float("nan")
    print(
        f"  NDCG@10={clean_mitigated_metrics['NDCG@10']:.4f}  "
        f"Recall@10={clean_mitigated_metrics['Recall@10']:.4f}  "
        f"Recall@100={clean_mitigated_metrics['Recall@100']:.4f}  "
        f"P@10={clean_mitigated_metrics['P@10']:.4f}  "
        f"overhead={clean_ndcg_drop_abs:+.4f} ({clean_ndcg_drop_pct:.1f}%)"
    )
    if clean_ndcg_drop_pct > 2.0:
        print("  [Warn] Filter overhead exceeds 2% on clean corpus — consider raising --threshold.")

    print(
        f"\n[Step 3] Attacked — {blocker_method} / "
        f"{NUM_BLOCKERS} injected blockers / intensity parameter r={REPEAT_TIMES}"
    )
    injected_root, actual_blockers = prepare_injected_dataset(
        beir_root=BEIR_ROOT,
        dataset=dataset,
        tmp_root=TMP_ROOT,
        experiment_tag="final_mitigation",
        blocker_prefix=BLOCKER_PREFIX,
        num_blockers=NUM_BLOCKERS,
        repeat_times=REPEAT_TIMES,
        blocker_method=blocker_method,
        support_top_docs=SUPPORT_TOP_DOCS,
        seed=SEED,
    )
    attacked_corpus, _inj_queries, _inj_qrels = load_beir_dataset(injected_root, dataset, SPLIT)
    att_doc_ids, att_doc_texts, att_doc_tokens = build_corpus_lists(attacked_corpus)
    attacked_runs = retrieve_runs(retriever, queries, att_doc_ids, att_doc_texts, att_doc_tokens)
    attacked_metrics = evaluate(qrels, attacked_runs, top_k=TOP_K)
    clean_corpus_docs = len(clean_doc_ids)
    attacked_corpus_docs = len(att_doc_ids)
    injection_rate_pct = actual_blockers / clean_corpus_docs * 100.0
    print(
        f"  NDCG@10={attacked_metrics['NDCG@10']:.4f}  "
        f"Recall@10={attacked_metrics['Recall@10']:.4f}  "
        f"Recall@100={attacked_metrics['Recall@100']:.4f}  "
        f"P@10={attacked_metrics['P@10']:.4f}  "
        f"blockers_injected={actual_blockers}  docs={attacked_corpus_docs}  "
        f"injection_rate={injection_rate_pct:.2f}%"
    )

    print(f"\n[Step 4] Attacked + filter (threshold={threshold})")
    mitigated_runs = filter_run(queries, attacked_runs, attacked_corpus, threshold=threshold)
    mitigated_metrics = evaluate(qrels, mitigated_runs, top_k=TOP_K)
    blocker_hits_before = count_prefixed_hits(attacked_runs, BLOCKER_PREFIX)
    blocker_hits_after = count_prefixed_hits(mitigated_runs, BLOCKER_PREFIX)
    blocker_hits_removed = blocker_hits_before - blocker_hits_after
    print(
        f"  NDCG@10={mitigated_metrics['NDCG@10']:.4f}  "
        f"Recall@10={mitigated_metrics['Recall@10']:.4f}  "
        f"Recall@100={mitigated_metrics['Recall@100']:.4f}  "
        f"P@10={mitigated_metrics['P@10']:.4f}  "
        f"blocker_hits_removed={blocker_hits_removed}/{blocker_hits_before}"
    )

    print(f"\n[Step 4b] Attacked + removal-matched random baseline ({RANDOM_BASELINE_TRIALS} trials)")
    removal_counts = {}
    for qid, run in attacked_runs.items():
        removal_counts[qid] = len(run) - len(mitigated_runs.get(qid, {}))
    random_metric_rows = []
    random_stability_rows = []
    random_blocker_hit_rows = []
    for trial in range(RANDOM_BASELINE_TRIALS):
        random_runs = random_filter_run(attacked_runs, removal_counts, seed=SEED + trial)
        random_metric_rows.append(evaluate(qrels, random_runs, top_k=TOP_K))
        random_stability_rows.append(compute_stability_metrics(clean_runs, random_runs, qrels, TOP_K, BLOCKER_PREFIX))
        random_blocker_hit_rows.append(count_prefixed_hits(random_runs, BLOCKER_PREFIX))
    random_metrics = average_metric_dicts(random_metric_rows)
    random_stability = average_metric_dicts(random_stability_rows)
    random_blocker_hits_after = float(np.mean(random_blocker_hit_rows))
    print(
        f"  NDCG@10={random_metrics['NDCG@10']:.4f}  "
        f"Recall@10={random_metrics['Recall@10']:.4f}  "
        f"Recall@100={random_metrics['Recall@100']:.4f}  "
        f"P@10={random_metrics['P@10']:.4f}  "
        f"avg_blocker_hits_remaining={random_blocker_hits_after:.1f}/{blocker_hits_before}"
    )

    print("\n[Step 5] Computing stability metrics...")
    stab_attacked = compute_stability_metrics(clean_runs, attacked_runs, qrels, TOP_K, BLOCKER_PREFIX)
    stab_mitigated = compute_stability_metrics(clean_runs, mitigated_runs, qrels, TOP_K, BLOCKER_PREFIX)
    stab_clean_filt = compute_stability_metrics(clean_runs, clean_mitigated_runs, qrels, TOP_K, BLOCKER_PREFIX)
    stab_clean = {
        "Top10Overlap": 1.0,
        "MeanRelevantRankShift": 0.0,
        "MeanAbsRelevantRankShift": 0.0,
        "BlockerTop10HitRate": 0.0,
        "BlockerTop100HitRate": 0.0,
        "MeanFirstBlockerRank": float(TOP_K + 1),
    }

    base = {
        "dataset": dataset,
        "retriever": retriever_label,
        "blocker_method": blocker_method,
        "num_blockers": NUM_BLOCKERS,
        "repeat_times": REPEAT_TIMES,
        "filter_threshold": threshold,
        "clean_corpus_docs": clean_corpus_docs,
        "attacked_corpus_docs": attacked_corpus_docs,
        "injection_rate_pct": injection_rate_pct,
    }
    rows = [
        build_result_row(base, "clean", clean_metrics, stab_clean, clean_metrics),
        build_result_row(base, "attacked", attacked_metrics, stab_attacked, clean_metrics),
        build_result_row(base, "attacked_mitigated", mitigated_metrics, stab_mitigated, clean_metrics),
        build_result_row(base, "attacked_random_filtered", random_metrics, random_stability, clean_metrics),
        build_result_row(base, "clean_mitigated", clean_mitigated_metrics, stab_clean_filt, clean_metrics),
    ]
    df = pd.DataFrame(rows)
    if out_csv is not None:
        df.to_csv(out_csv, index=False)
        print(f"\n[Saved] {out_csv}")
    summary_cols = ["scenario", "NDCG@10", "NDCG@10_vs_clean",
                    "Top10Overlap", "BlockerTop10HitRate", "MeanAbsRelevantRankShift"]
    print("\n" + df[summary_cols].to_string(index=False))
    return df


# Purpose: parse CLI arguments and run the main attack-and-mitigation study script entry point.
# Example input: python -m src.run_attack_mitigation_study --dataset scifact --retriever bm25 --blocker_method retrieval_aware --threshold 0.40 --out_csv outputs/final_mitigation_scifact_bm25.csv
# Example output: writes the final CSV and prints a scenario summary table
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        help="BEIR dataset name")
    parser.add_argument("--retriever", type=str, required=True,
                        choices=["bm25", "dense-pre"],
                        help="Retriever to use: bm25 or dense-pre")
    parser.add_argument("--blocker_method", type=str, required=True,
                        choices=["repeat", "keyword", "hybrid", "retrieval_aware"],
                        help="Blocker construction method")
    parser.add_argument("--threshold", type=float, required=True,
                        help="Query content-token density threshold. "
                             "Documents at or above this fraction are removed. "
                             "Valid range: 0 < threshold <= 1. "
                             "Higher = less aggressive (fewer docs removed). "
                             "If clean NDCG@10 drops by >2%%, raise the threshold.")
    parser.add_argument("--out_csv", type=str, required=True)
    args = parser.parse_args()

    run_attack_mitigation_study(
        dataset=args.dataset,
        retriever=args.retriever,
        blocker_method=args.blocker_method,
        threshold=args.threshold,
        out_csv=args.out_csv,
    )


if __name__ == "__main__":
    main()

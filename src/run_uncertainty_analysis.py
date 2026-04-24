#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Paired bootstrap uncertainty analysis for retained retrieval comparisons.

This script keeps the main mitigation CSV schema untouched. It reruns the
retained pipeline for one dataset/retriever pair, computes per-query NDCG@10,
and exports bootstrap confidence intervals for the main paired deltas.

Example:
  conda run -n ml_gpu python -m src.run_uncertainty_analysis \\
      --dataset scifact \\
      --retriever bm25 \\
      --blocker_method retrieval_aware \\
      --threshold 0.40 \\
      --out_csv outputs/final_uncertainty_scifact_bm25.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

from src.beir_retrieval import (
    build_corpus_lists,
    evaluate_per_query,
    load_beir_dataset,
)
from src.blocker_injection import prepare_injected_dataset
from src.run_attack_mitigation_study import (
    BEIR_ROOT,
    BLOCKER_PREFIX,
    NUM_BLOCKERS,
    RANDOM_BASELINE_TRIALS,
    REPEAT_TIMES,
    SEED,
    SPLIT,
    SUPPORT_TOP_DOCS,
    TMP_ROOT,
    TOP_K,
    filter_run,
    random_filter_run,
    require_density_threshold,
    retrieve_runs,
)
from src.utils import require_dir


# Purpose: bootstrap a paired mean difference and return the observed delta together with a percentile confidence interval.
# Example input: baseline=[0.7, 0.6, 0.5], compare=[0.6, 0.55, 0.52], num_bootstrap=1000, seed=42
# Example output shape: {"mean_delta": -0.043333333333333335, "ci_low": -0.1, "ci_high": 0.01}
def bootstrap_mean_delta(
    baseline: np.ndarray,
    compare: np.ndarray,
    num_bootstrap: int,
    seed: int,
) -> dict[str, float]:
    if baseline.shape != compare.shape:
        raise ValueError("baseline and compare must have the same shape")
    if baseline.ndim != 1:
        raise ValueError("baseline and compare must be 1-D arrays")
    if len(baseline) == 0:
        raise ValueError("paired arrays must not be empty")

    delta = compare - baseline
    rng = np.random.default_rng(seed)
    means = []
    n = len(delta)
    for _ in range(num_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        means.append(float(np.mean(delta[sample_idx])))
    means = np.array(means, dtype=float)
    return {
        "mean_delta": float(np.mean(delta)),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
    }


# Purpose: align two per-query metric dicts on shared query ids and return paired NDCG@10 arrays.
# Example input: baseline={"2": {"NDCG@10": 1.0}}, compare={"2": {"NDCG@10": 0.8}}
# Example output shape: (array([1.0]), array([0.8]), ["2"])
def paired_ndcg_arrays(
    baseline: dict[str, dict[str, float]],
    compare: dict[str, dict[str, float]],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    qids = sorted(set(baseline.keys()) & set(compare.keys()))
    if len(qids) == 0:
        raise ValueError("no shared query ids between paired metric dictionaries")
    baseline_values = np.array([float(baseline[qid]["NDCG@10"]) for qid in qids], dtype=float)
    compare_values = np.array([float(compare[qid]["NDCG@10"]) for qid in qids], dtype=float)
    return baseline_values, compare_values, qids


# Purpose: run one retained uncertainty analysis and export paired bootstrap intervals for the main NDCG@10 deltas.
# Example input: dataset="scifact", retriever="bm25", blocker_method="retrieval_aware", threshold=0.40, out_csv="outputs/final_uncertainty_scifact_bm25.csv"
# Example output: a CSV with rows such as clean->attacked and attacked->attacked_mitigated
def run_uncertainty_analysis(
    dataset: str,
    retriever: str,
    blocker_method: str,
    threshold: float,
    out_csv: str,
    num_bootstrap: int,
) -> pd.DataFrame:
    require_density_threshold(threshold)
    require_dir(BEIR_ROOT)
    os.makedirs(TMP_ROOT, exist_ok=True)
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    clean_corpus, queries, qrels = load_beir_dataset(BEIR_ROOT, dataset, SPLIT)
    clean_doc_ids, clean_doc_texts, clean_doc_tokens = build_corpus_lists(clean_corpus)
    clean_runs = retrieve_runs(retriever, queries, clean_doc_ids, clean_doc_texts, clean_doc_tokens)
    clean_per_query = evaluate_per_query(qrels, clean_runs, top_k=TOP_K)
    clean_corpus_docs = len(clean_doc_ids)

    injected_root, _actual_blockers = prepare_injected_dataset(
        beir_root=BEIR_ROOT,
        dataset=dataset,
        tmp_root=TMP_ROOT,
        experiment_tag="final_uncertainty",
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
    attacked_per_query = evaluate_per_query(qrels, attacked_runs, top_k=TOP_K)
    attacked_corpus_docs = len(att_doc_ids)
    injection_rate_pct = _actual_blockers / clean_corpus_docs * 100.0

    mitigated_runs = filter_run(queries, attacked_runs, attacked_corpus, threshold=threshold)
    mitigated_per_query = evaluate_per_query(qrels, mitigated_runs, top_k=TOP_K)

    removal_counts = {}
    for qid, run in attacked_runs.items():
        removal_counts[qid] = len(run) - len(mitigated_runs.get(qid, {}))
    random_per_query_trials = []
    for trial in range(RANDOM_BASELINE_TRIALS):
        random_runs = random_filter_run(attacked_runs, removal_counts, seed=SEED + trial)
        random_per_query_trials.append(evaluate_per_query(qrels, random_runs, top_k=TOP_K))

    qids = sorted(set(clean_per_query.keys()) & set(attacked_per_query.keys()) & set(mitigated_per_query.keys()))
    if len(qids) == 0:
        raise RuntimeError("no shared query ids across clean/attacked/mitigated runs")

    random_mean_per_query = {}
    for qid in qids:
        random_mean_per_query[qid] = {
            "NDCG@10": float(np.mean([trial[qid]["NDCG@10"] for trial in random_per_query_trials])),
        }

    comparisons = [
        ("clean", "attacked", clean_per_query, attacked_per_query),
        ("attacked", "attacked_random_filtered", attacked_per_query, random_mean_per_query),
        ("attacked", "attacked_mitigated", attacked_per_query, mitigated_per_query),
    ]

    rows = []
    for compare_from, compare_to, baseline_dict, compare_dict in comparisons:
        baseline_values, compare_values, paired_qids = paired_ndcg_arrays(baseline_dict, compare_dict)
        stats = bootstrap_mean_delta(
            baseline=baseline_values,
            compare=compare_values,
            num_bootstrap=num_bootstrap,
            seed=SEED,
        )
        rows.append({
            "dataset": dataset,
            "retriever": retriever,
            "blocker_method": blocker_method,
            "num_blockers": _actual_blockers,
            "repeat_times": REPEAT_TIMES,
            "filter_threshold": threshold,
            "clean_corpus_docs": clean_corpus_docs,
            "attacked_corpus_docs": attacked_corpus_docs,
            "injection_rate_pct": injection_rate_pct,
            "comparison_from": compare_from,
            "comparison_to": compare_to,
            "metric": "NDCG@10",
            "num_queries": len(paired_qids),
            **stats,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\n[Saved] {out_csv}")
    return df


# Purpose: parse CLI arguments and run the paired bootstrap uncertainty export.
# Example input: python -m src.run_uncertainty_analysis --dataset scifact --retriever bm25 --blocker_method retrieval_aware --threshold 0.40 --out_csv outputs/final_uncertainty_scifact_bm25.csv
# Example output: writes a compact CSV of paired NDCG@10 deltas and confidence intervals
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--retriever", type=str, required=True, choices=["bm25", "dense-pre"])
    parser.add_argument("--blocker_method", type=str, required=True,
                        choices=["repeat", "keyword", "hybrid", "retrieval_aware"])
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--num_bootstrap", type=int, default=5000)
    parser.add_argument("--out_csv", type=str, required=True)
    args = parser.parse_args()

    run_uncertainty_analysis(
        dataset=args.dataset,
        retriever=args.retriever,
        blocker_method=args.blocker_method,
        threshold=args.threshold,
        out_csv=args.out_csv,
        num_bootstrap=args.num_bootstrap,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Method ablation for the blocker-document mitigation pipeline.

Runs run_attack_mitigation_study for four blocker methods (repeat, keyword, hybrid, retrieval_aware)
on SciFact + BM25 and combines the results into a single CSV for comparison.

The output contains 4 rows per method (clean, attacked, attacked_mitigated, clean_mitigated),
so 16 rows total. The 'clean' row is the same for all four methods because the clean corpus
does not change — it is included for easy plotting.

Example run:
  conda run -n ml_gpu python -m src.run_method_ablation \\
      --threshold 0.40 \\
      --out_csv outputs/final_method_ablation_scifact_bm25.csv
"""

import argparse
import os

import pandas as pd

from src.run_attack_mitigation_study import run_attack_mitigation_study

METHODS = ["repeat", "keyword", "hybrid", "retrieval_aware"]


# Purpose: run the method ablation by calling the main attack-and-mitigation study once per blocker method, then combining the results into one CSV.
# Example input: python -m src.run_method_ablation --dataset scifact --retriever bm25 --threshold 0.40 --out_csv outputs/final_method_ablation_scifact_bm25.csv
# Example output: writes outputs/final_method_ablation_scifact_bm25.csv
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--retriever", type=str, required=True,
                        choices=["bm25", "dense-pre"])
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    all_frames = []
    for method in METHODS:
        print(f"\n{'=' * 60}")
        print(f"[Ablation] method={method}  dataset={args.dataset}  retriever={args.retriever}")
        print(f"{'=' * 60}")
        df = run_attack_mitigation_study(
            dataset=args.dataset,
            retriever=args.retriever,
            blocker_method=method,
            threshold=args.threshold,
            out_csv=None,
        )
        all_frames.append(df)

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(args.out_csv, index=False)
    print(f"\n[Saved] {args.out_csv}  ({len(combined)} rows)")

    # Quick summary: attacked and attacked_mitigated rows only.
    summary_cols = ["blocker_method", "scenario", "NDCG@10", "NDCG@10_vs_clean",
                    "BlockerTop10HitRate"]
    subset = combined[combined["scenario"].isin(["attacked", "attacked_mitigated"])]
    print("\n" + subset[summary_cols].to_string(index=False))


if __name__ == "__main__":
    main()

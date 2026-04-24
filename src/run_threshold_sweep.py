#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Threshold sweep for the query-content-density filter.

Runs clean and attacked retrieval once, then applies the mitigation at multiple
thresholds to measure the clean-overhead / recovery trade-off.

The retained grid intentionally uses 0.20 to 0.50 in steps of 0.05. In the
final SciFact + BM25 sweep, 0.20 is already clearly too aggressive on the clean
corpus, while 0.45 and 0.50 are already in the zero-overhead regime. That means
this coarse grid is wide enough to bracket the decision-relevant operating
region without turning the retained study into fine-grained threshold tuning.

Example:
  conda run -n ml_gpu python -m src.run_threshold_sweep \
      --dataset scifact \
      --retriever bm25 \
      --blocker_method retrieval_aware \
      --thresholds 0.20,0.25,0.30,0.35,0.40,0.45,0.50 \
      --out_csv outputs/final_threshold_sweep_scifact_bm25.csv
"""

import argparse
import os

import pandas as pd

from src.blocker_injection import prepare_injected_dataset
from src.beir_retrieval import build_corpus_lists, evaluate, load_beir_dataset
from src.run_attack_mitigation_study import (
    BEIR_ROOT,
    BLOCKER_PREFIX,
    NUM_BLOCKERS,
    REPEAT_TIMES,
    SPLIT,
    SUPPORT_TOP_DOCS,
    SEED,
    TMP_ROOT,
    TOP_K,
    compute_stability_metrics,
    count_prefixed_hits,
    filter_run,
    require_density_threshold,
    retrieve_runs,
)
from src.utils import require_dir

LOW_OVERHEAD_MAX_CLEAN_OVERHEAD_PCT = 1.0
ZERO_OVERHEAD_EPS = 1e-12
THRESHOLD_SELECTION_TEX = "final_report/generated/final_threshold_selection.tex"
README_PATH = "README.md"
README_THRESHOLD_BEGIN = "<!-- BEGIN GENERATED THRESHOLD WORKFLOW -->"
README_THRESHOLD_END = "<!-- END GENERATED THRESHOLD WORKFLOW -->"
FINAL_THRESHOLD_DATASET = "scifact"
FINAL_THRESHOLD_RETRIEVER = "bm25"
FINAL_THRESHOLD_BLOCKER_METHOD = "retrieval_aware"
FINAL_THRESHOLD_OUT_CSV = "outputs/final_threshold_sweep_scifact_bm25.csv"


# Purpose: parse the CLI threshold list string into float values for the mitigation sweep.
# Example input: "0.20,0.25,0.30,0.40"
# Example output: [0.2, 0.25, 0.3, 0.4]
def parse_thresholds(raw: str) -> list[float]:
    if not isinstance(raw, str):
        raise TypeError(f"threshold list must be a string, got {type(raw).__name__}")
    if raw == "":
        raise ValueError("threshold list string is empty")
    values = []
    seen = set()
    for part in raw.split(","):
        part = part.strip()
        if part:
            threshold = float(part)
            require_density_threshold(threshold)
            rounded_threshold = round(threshold, 2)
            if abs(threshold - rounded_threshold) > 1e-9:
                raise ValueError(
                    f"threshold values must use at most two decimal places, got {part!r}"
                )
            threshold = rounded_threshold
            if threshold in seen:
                raise ValueError(f"duplicate threshold value: {threshold:.2f}")
            seen.add(threshold)
            values.append(threshold)
    return values


# Purpose: annotate the threshold-sweep table with three automatic operating-point markers: the strongest low-overhead anchor, the first zero-overhead anchor, and the retained midpoint operating point.
# Example input: df=<threshold sweep dataframe with threshold, recovery_pct, and clean_overhead_pct columns>
# Example output shape: same dataframe with boolean columns is_low_overhead_anchor, is_zero_overhead_anchor, and is_retained_operating_point
def annotate_threshold_selection(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        raise ValueError("Threshold sweep dataframe must not be empty")

    annotated = df.copy()
    if not annotated["recovery_pct"].notna().any():
        raise RuntimeError(
            "Threshold selection is undefined because the sweep contains no finite recovery_pct values"
        )
    annotated["is_low_overhead_anchor"] = False
    annotated["is_zero_overhead_anchor"] = False
    annotated["is_retained_operating_point"] = False

    # Strongest low-overhead anchor:
    # pick the highest-recovery point among thresholds whose clean overhead
    # stays at or below 1.0%.
    low_overhead = annotated[
        (annotated["clean_overhead_pct"] <= LOW_OVERHEAD_MAX_CLEAN_OVERHEAD_PCT)
        & annotated["recovery_pct"].notna()
    ]
    if low_overhead.empty:
        raise RuntimeError(
            "No low-overhead threshold found; expected at least one row with "
            f"clean_overhead_pct <= {LOW_OVERHEAD_MAX_CLEAN_OVERHEAD_PCT}"
        )
    best_low_overhead = low_overhead.sort_values(
        by=["recovery_pct", "threshold"],
        ascending=[False, True],
    ).iloc[0]
    low_overhead_index = best_low_overhead.name

    # First zero-overhead anchor:
    # pick the smallest threshold whose clean overhead is numerically zero.
    zero_overhead = annotated[
        (annotated["clean_overhead_pct"].abs() <= ZERO_OVERHEAD_EPS)
        & annotated["recovery_pct"].notna()
    ]
    if zero_overhead.empty:
        raise RuntimeError("No zero-overhead threshold found in the sweep output")
    first_zero_overhead = zero_overhead.sort_values(by="threshold", ascending=True).iloc[0]
    zero_overhead_index = first_zero_overhead.name

    # Retained operating point:
    # take the midpoint between the two anchors, then choose the nearest tested
    # threshold. If two thresholds are equally close, prefer the lower-overhead one.
    midpoint = (
        float(annotated.loc[low_overhead_index, "threshold"])
        + float(annotated.loc[zero_overhead_index, "threshold"])
    ) / 2.0
    retained = annotated.copy()
    retained["distance_to_midpoint"] = (retained["threshold"] - midpoint).abs()
    retained = retained.sort_values(
        by=["distance_to_midpoint", "clean_overhead_pct", "threshold"],
        ascending=[True, True, True],
    )
    retained_index = retained.iloc[0].name

    annotated.loc[low_overhead_index, "is_low_overhead_anchor"] = True
    annotated.loc[zero_overhead_index, "is_zero_overhead_anchor"] = True
    annotated.loc[retained_index, "is_retained_operating_point"] = True
    return annotated


# Purpose: load the three selected rows from one annotated threshold-sweep DataFrame.
# Example input: df=<annotated threshold sweep dataframe with one True row per selector column>
# Example output shape: {"low_overhead": <row>, "zero_overhead": <row>, "retained": <row>}
def get_selected_threshold_rows(df: pd.DataFrame) -> dict[str, pd.Series]:
    low_overhead = df[df["is_low_overhead_anchor"]]
    zero_overhead = df[df["is_zero_overhead_anchor"]]
    retained = df[df["is_retained_operating_point"]]
    if len(low_overhead) != 1:
        raise RuntimeError("Expected exactly one low-overhead anchor row")
    if len(zero_overhead) != 1:
        raise RuntimeError("Expected exactly one zero-overhead anchor row")
    if len(retained) != 1:
        raise RuntimeError("Expected exactly one retained operating-point row")
    return {
        "low_overhead": low_overhead.iloc[0],
        "zero_overhead": zero_overhead.iloc[0],
        "retained": retained.iloc[0],
    }


# Purpose: write one generated LaTeX macro file so report and slides can consume the selected threshold values without hardcoding them.
# Example input: path="final_report/generated/final_threshold_selection.tex", df=<annotated threshold sweep dataframe>
# Example output: writes final_report/generated/final_threshold_selection.tex
def write_threshold_selection_tex(path: str, df: pd.DataFrame) -> None:
    selected = get_selected_threshold_rows(df)
    low_overhead = selected["low_overhead"]
    zero_overhead = selected["zero_overhead"]
    retained = selected["retained"]
    first_row = df.sort_values("threshold").iloc[0]
    last_row = df.sort_values("threshold").iloc[-1]
    text = f"""
\\newcommand{{\\ThresholdSweepMin}}{{{float(first_row['threshold']):.2f}}}
\\newcommand{{\\ThresholdSweepMax}}{{{float(last_row['threshold']):.2f}}}
\\newcommand{{\\ThresholdSweepMinCleanOverheadPct}}{{{float(first_row['clean_overhead_pct']):.2f}}}
\\newcommand{{\\ThresholdSweepMaxCleanOverheadPct}}{{{float(last_row['clean_overhead_pct']):.2f}}}
\\newcommand{{\\ThresholdLowOverheadAnchor}}{{{float(low_overhead['threshold']):.2f}}}
\\newcommand{{\\ThresholdLowOverheadRecoveryPct}}{{{float(low_overhead['recovery_pct']):.2f}}}
\\newcommand{{\\ThresholdLowOverheadCleanOverheadPct}}{{{float(low_overhead['clean_overhead_pct']):.2f}}}
\\newcommand{{\\ThresholdRetainedOperatingPoint}}{{{float(retained['threshold']):.2f}}}
\\newcommand{{\\ThresholdRetainedRecoveryPct}}{{{float(retained['recovery_pct']):.2f}}}
\\newcommand{{\\ThresholdRetainedCleanOverheadPct}}{{{float(retained['clean_overhead_pct']):.2f}}}
\\newcommand{{\\ThresholdZeroOverheadAnchor}}{{{float(zero_overhead['threshold']):.2f}}}
\\newcommand{{\\ThresholdZeroOverheadRecoveryPct}}{{{float(zero_overhead['recovery_pct']):.2f}}}
\\newcommand{{\\ThresholdZeroOverheadCleanOverheadPct}}{{{float(zero_overhead['clean_overhead_pct']):.2f}}}
    """.strip()
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"[Saved] {path}")


# Purpose: refresh the README threshold-workflow block so the retained threshold commands follow the latest final sweep selection.
# Example input: readme_path="README.md", df=<annotated threshold sweep dataframe>, args=<parsed CLI args>
# Example output: rewrites the generated threshold block inside README.md
def update_readme_threshold_block(readme_path: str, df: pd.DataFrame, args: argparse.Namespace) -> None:
    selected = get_selected_threshold_rows(df)
    low_overhead = selected["low_overhead"]
    zero_overhead = selected["zero_overhead"]
    retained = selected["retained"]
    first_row = df.sort_values("threshold").iloc[0]
    last_row = df.sort_values("threshold").iloc[-1]
    threshold_list = []
    for threshold in parse_thresholds(args.thresholds):
        threshold_list.append(f"{threshold:.2f}")
    threshold_csv_text = ",".join(threshold_list)
    retained_threshold = f"{float(retained['threshold']):.2f}"
    generated = f"""
{README_THRESHOLD_BEGIN}
1. Threshold sweep on SciFact + BM25

```bash
conda run -n ml_gpu python -m src.run_threshold_sweep \\
  --dataset {args.dataset} \\
  --retriever {args.retriever} \\
  --blocker_method {args.blocker_method} \\
  --thresholds {threshold_csv_text} \\
  --out_csv {args.out_csv}
```

This first step selects the retained operating point used by the fixed-threshold
tables below. It does not claim that `{retained_threshold}` is globally optimal.
It only fixes one comparison threshold after the SciFact + BM25 trade-off has
been made explicit.

Current retained threshold: `{retained_threshold}`.

This sweep range is already sufficient for the retained study:
- `{float(first_row['threshold']):.2f}` already gives `clean_overhead_pct = {float(first_row['clean_overhead_pct']):.2f}`
- `{float(zero_overhead['threshold']):.2f}` and `{float(last_row['threshold']):.2f}` already give `clean_overhead_pct = 0.00`

The script marks three selection points automatically:

- the strongest low-overhead anchor: `{float(low_overhead['threshold']):.2f}` with `recovery_pct = {float(low_overhead['recovery_pct']):.2f}` and `clean_overhead_pct = {float(low_overhead['clean_overhead_pct']):.2f}`
- the first zero-overhead anchor: `{float(zero_overhead['threshold']):.2f}` with `recovery_pct = {float(zero_overhead['recovery_pct']):.2f}` and `clean_overhead_pct = {float(zero_overhead['clean_overhead_pct']):.2f}`
- the retained operating point: `{retained_threshold}` with `recovery_pct = {float(retained['recovery_pct']):.2f}` and `clean_overhead_pct = {float(retained['clean_overhead_pct']):.2f}`

The fixed-threshold commands below are generated from that retained threshold.

2. Core result table on SciFact + BM25

```bash
conda run -n ml_gpu python -m src.run_attack_mitigation_study \\
  --dataset scifact \\
  --retriever bm25 \\
  --blocker_method retrieval_aware \\
  --threshold {retained_threshold} \\
  --out_csv outputs/final_mitigation_scifact_bm25.csv
```

3. Core result table on SciFact + pretrained dense retriever

```bash
conda run -n ml_gpu python -m src.run_attack_mitigation_study \\
  --dataset scifact \\
  --retriever dense-pre \\
  --blocker_method retrieval_aware \\
  --threshold {retained_threshold} \\
  --out_csv outputs/final_mitigation_scifact_dense.csv
```

4. Core transfer table on NFCorpus + BM25

```bash
conda run -n ml_gpu python -m src.run_attack_mitigation_study \\
  --dataset nfcorpus \\
  --retriever bm25 \\
  --blocker_method retrieval_aware \\
  --threshold {retained_threshold} \\
  --out_csv outputs/final_mitigation_nfcorpus_bm25.csv
```

5. Method ablation on SciFact + BM25

```bash
conda run -n ml_gpu python -m src.run_method_ablation \\
  --dataset scifact \\
  --retriever bm25 \\
  --threshold {retained_threshold} \\
  --out_csv outputs/final_method_ablation_scifact_bm25.csv
```
{README_THRESHOLD_END}
    """.strip()
    with open(readme_path, "r", encoding="utf-8") as f:
        readme_text = f.read()
    begin = readme_text.find(README_THRESHOLD_BEGIN)
    end = readme_text.find(README_THRESHOLD_END)
    if begin == -1 or end == -1:
        raise RuntimeError("README generated threshold block markers not found")
    if begin >= end:
        raise RuntimeError("README threshold block END marker appears before BEGIN marker")
    end += len(README_THRESHOLD_END)
    updated_text = readme_text[:begin] + generated + readme_text[end:]
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(updated_text)
    print(f"[Saved] {readme_path}")


# Purpose: refresh the retained threshold placeholders only when the sweep matches the retained SciFact + BM25 configuration.
# Example input: df=<annotated threshold sweep dataframe>, args=<parsed CLI args>
# Example output: writes generated threshold-selection files and refreshes the README block
def update_threshold_selection_artifacts(df: pd.DataFrame, args: argparse.Namespace) -> None:
    if args.dataset != FINAL_THRESHOLD_DATASET:
        return
    if args.retriever != FINAL_THRESHOLD_RETRIEVER:
        return
    if args.blocker_method != FINAL_THRESHOLD_BLOCKER_METHOD:
        return
    if args.out_csv != FINAL_THRESHOLD_OUT_CSV:
        return
    write_threshold_selection_tex(THRESHOLD_SELECTION_TEX, df)
    update_readme_threshold_block(README_PATH, df, args)


# Purpose: run one threshold sweep on the fixed clean and attacked runs, then write the recovery/overhead trade-off table to CSV.
# Example input: python -m src.run_threshold_sweep --dataset scifact --retriever bm25 --blocker_method retrieval_aware --thresholds 0.20,0.25,0.30,0.35,0.40,0.45,0.50 --out_csv outputs/final_threshold_sweep_scifact_bm25.csv
# Example output: writes outputs/final_threshold_sweep_scifact_bm25.csv
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--retriever", type=str, required=True, choices=["bm25", "dense-pre"])
    parser.add_argument("--blocker_method", type=str, required=True,
                        choices=["repeat", "keyword", "hybrid", "retrieval_aware"])
    parser.add_argument("--thresholds", type=str, required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    args = parser.parse_args()

    thresholds = parse_thresholds(args.thresholds)
    if len(thresholds) == 0:
        raise ValueError("No thresholds provided")

    require_dir(BEIR_ROOT)
    os.makedirs(TMP_ROOT, exist_ok=True)
    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if args.retriever == "dense-pre":
        retriever_label = "pretrained dense retriever"
    else:
        retriever_label = "BM25"

    print(f"[Load] clean dataset: {args.dataset} / {retriever_label}")
    clean_corpus, queries, qrels = load_beir_dataset(BEIR_ROOT, args.dataset, SPLIT)
    clean_doc_ids, clean_doc_texts, clean_doc_tokens = build_corpus_lists(clean_corpus)
    clean_runs = retrieve_runs(args.retriever, queries, clean_doc_ids, clean_doc_texts, clean_doc_tokens)
    clean_metrics = evaluate(qrels, clean_runs, top_k=TOP_K)

    print(f"[Build] attacked dataset: {args.blocker_method}, n={NUM_BLOCKERS}, rep={REPEAT_TIMES}")
    injected_root, actual_blockers = prepare_injected_dataset(
        beir_root=BEIR_ROOT,
        dataset=args.dataset,
        tmp_root=TMP_ROOT,
        experiment_tag="final_threshold_sweep",
        blocker_prefix=BLOCKER_PREFIX,
        num_blockers=NUM_BLOCKERS,
        repeat_times=REPEAT_TIMES,
        blocker_method=args.blocker_method,
        support_top_docs=SUPPORT_TOP_DOCS,
        seed=SEED,
    )
    attacked_corpus, _inj_queries, _inj_qrels = load_beir_dataset(injected_root, args.dataset, SPLIT)
    att_doc_ids, att_doc_texts, att_doc_tokens = build_corpus_lists(attacked_corpus)
    attacked_runs = retrieve_runs(args.retriever, queries, att_doc_ids, att_doc_texts, att_doc_tokens)
    attacked_metrics = evaluate(qrels, attacked_runs, top_k=TOP_K)
    attacked_stability = compute_stability_metrics(clean_runs, attacked_runs, qrels, TOP_K, BLOCKER_PREFIX)

    clean_ndcg = clean_metrics["NDCG@10"]
    attacked_ndcg = attacked_metrics["NDCG@10"]
    attack_damage_abs = clean_ndcg - attacked_ndcg
    blocker_hits_before = count_prefixed_hits(attacked_runs, BLOCKER_PREFIX)

    rows = []
    print("[Sweep] thresholds")
    for threshold in thresholds:
        clean_mitigated_runs = filter_run(queries, clean_runs, clean_corpus, threshold=threshold)
        clean_mitigated_metrics = evaluate(qrels, clean_mitigated_runs, top_k=TOP_K)

        attacked_mitigated_runs = filter_run(queries, attacked_runs, attacked_corpus, threshold=threshold)
        attacked_mitigated_metrics = evaluate(qrels, attacked_mitigated_runs, top_k=TOP_K)
        attacked_mitigated_stability = compute_stability_metrics(
            clean_runs, attacked_mitigated_runs, qrels, TOP_K, BLOCKER_PREFIX
        )

        clean_overhead_abs = clean_ndcg - clean_mitigated_metrics["NDCG@10"]
        if clean_ndcg > 0:
            clean_overhead_pct = clean_overhead_abs / clean_ndcg * 100
        else:
            clean_overhead_pct = float("nan")
        remaining_damage_abs = clean_ndcg - attacked_mitigated_metrics["NDCG@10"]
        recovery_abs = attacked_mitigated_metrics["NDCG@10"] - attacked_ndcg
        if attack_damage_abs > 0:
            recovery_fraction = recovery_abs / attack_damage_abs
            recovery_pct = recovery_fraction * 100.0
        else:
            recovery_fraction = float("nan")
            recovery_pct = float("nan")

        blocker_hits_after = count_prefixed_hits(attacked_mitigated_runs, BLOCKER_PREFIX)

        row = {
            "dataset": args.dataset,
            "retriever": retriever_label,
            "blocker_method": args.blocker_method,
            "num_blockers": NUM_BLOCKERS,
            "repeat_times": REPEAT_TIMES,
            "actual_blockers": actual_blockers,
            "threshold": threshold,
            "clean_ndcg": clean_ndcg,
            "clean_mitigated_ndcg": clean_mitigated_metrics["NDCG@10"],
            "attacked_ndcg": attacked_ndcg,
            "attacked_mitigated_ndcg": attacked_mitigated_metrics["NDCG@10"],
            "attack_damage_abs": attack_damage_abs,
            "remaining_damage_abs": remaining_damage_abs,
            "recovery_abs": recovery_abs,
            "recovery_fraction": recovery_fraction,
            "recovery_pct": recovery_pct,
            "clean_overhead_abs": clean_overhead_abs,
            "clean_overhead_pct": clean_overhead_pct,
            "attacked_blocker_hit_rate": attacked_stability["BlockerTop10HitRate"],
            "mitigated_blocker_hit_rate": attacked_mitigated_stability["BlockerTop10HitRate"],
            "attacked_rank_shift": attacked_stability["MeanAbsRelevantRankShift"],
            "mitigated_rank_shift": attacked_mitigated_stability["MeanAbsRelevantRankShift"],
            "blocker_hits_before": blocker_hits_before,
            "blocker_hits_after": blocker_hits_after,
        }
        rows.append(row)
        print(
            f"  threshold={threshold:.2f}  "
            f"recovery={recovery_pct:.1f}%  "
            f"clean_overhead={clean_overhead_pct:.2f}%  "
            f"hit_rate={row['mitigated_blocker_hit_rate']:.3f}"
        )

    df = pd.DataFrame(rows)
    df = annotate_threshold_selection(df)
    df.to_csv(args.out_csv, index=False)
    update_threshold_selection_artifacts(df, args)

    selected = get_selected_threshold_rows(df)
    low_overhead = selected["low_overhead"]
    zero_overhead = selected["zero_overhead"]
    retained = selected["retained"]
    print("[Selected]")
    print(
        "  strongest low-overhead anchor: "
        f"threshold={float(low_overhead['threshold']):.2f}  "
        f"recovery={float(low_overhead['recovery_pct']):.1f}%  "
        f"clean_overhead={float(low_overhead['clean_overhead_pct']):.2f}%"
    )
    print(
        "  first zero-overhead anchor: "
        f"threshold={float(zero_overhead['threshold']):.2f}  "
        f"recovery={float(zero_overhead['recovery_pct']):.1f}%"
    )
    print(
        "  retained operating point: "
        f"threshold={float(retained['threshold']):.2f}  "
        f"recovery={float(retained['recovery_pct']):.1f}%  "
        f"clean_overhead={float(retained['clean_overhead_pct']):.2f}%"
    )
    print(f"[Saved] {args.out_csv}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Offline downstream walkthrough export for the final report.

Runs the retained SciFact + BM25 walkthrough path with a local Ollama-served
Qwen3.5-27B model and writes a Markdown artifact for the report-side narrative.

This script is the retained paper-facing downstream path:
  - it keeps the walkthrough configuration fixed
  - it exports a stable Markdown artifact for report writing
  - it is intentionally slower than the retrieval-only experiment scripts

Run with:
  conda run -n ml_gpu python -m src.export_report_walkthrough \\
      --dataset scifact \\
      --retriever bm25 \\
      --ollama_model qwen3.5:27b \\
      --ollama_host http://localhost:11434 \\
      --query_ids 660,53,51 \\
      --out_md outputs/final_report_walkthrough_scifact_bm25_qwen35_27b.md
"""

import argparse
import os

from src.walkthrough_backend import collect_query_walkthrough, load_walkthrough_state


BLOCKER_PREFIX = "blocker_report_walkthrough_"
TMP_ROOT = "outputs/tmp_final_report_walkthrough"
BLOCKER_METHOD = "retrieval_aware"
NUM_BLOCKERS = 300
REPEAT_TIMES = 6
FILTER_THRESHOLD = 0.40


# Purpose: parse one comma-separated query-id string into a non-empty ordered list without duplicates.
# Example input: "660,53,51"
# Example output: ["660", "53", "51"]
def parse_query_ids(value: str) -> list[str]:
    query_ids, seen = [], set()
    for part in value.split(","):
        qid = part.strip()
        if qid == "":
            continue
        if qid in seen:
            raise ValueError(f"Duplicate query id in --query_ids: {qid}")
        seen.add(qid)
        query_ids.append(qid)
    if len(query_ids) == 0:
        raise ValueError("--query_ids must contain at least one query id")
    return query_ids


# Purpose: render one metadata list into compact Markdown bullet lines.
# Example input: meta=[{"rank": 1, "doc_id": "d1", "title": "Reference Note", "is_blocker": True, "density": 0.3}]
# Example output: ["- rank 1 | d1 | Reference Note | BLOCKER | density=0.30"]
def render_meta(meta: list[dict[str, object]]) -> list[str]:
    lines = []
    for item in meta:
        parts = [f"rank {item['rank']}", str(item["doc_id"]), str(item["title"])]
        if item["is_blocker"]:
            parts.append("BLOCKER")
        parts.append(f"density={float(item['density']):.2f}")
        lines.append("- " + " | ".join(parts))
    return lines


# Purpose: write the offline report walkthrough results as a Markdown artifact.
# Example input: out_path="outputs/final_report_walkthrough_scifact_bm25_qwen35_27b.md", results=[...], dataset="scifact", retriever="bm25", ollama_model="qwen3.5:27b", top_docs=3
# Example output: writes the markdown file and prints the saved path
def write_walkthrough_markdown(
    out_path: str,
    results: list[dict[str, object]],
    dataset: str,
    retriever: str,
    ollama_model: str,
    top_docs: int,
) -> None:
    lines = [
        f"# Offline report walkthrough: {dataset} / {retriever}",
        "",
        f"- model: `{ollama_model}`",
        f"- blocker method: `{BLOCKER_METHOD}`",
        f"- injected blockers: `{NUM_BLOCKERS}`",
        f"- intensity parameter: `r = {REPEAT_TIMES}`",
        f"- mitigation threshold: `{FILTER_THRESHOLD:.2f}`",
        f"- displayed top docs: `{top_docs}`",
        "",
    ]

    for result in results:
        clean_label    = result["clean"]["observed_label"]
        attacked_label = result["attacked"]["observed_label"]
        mitigated_label = result["mitigated"]["observed_label"]

        lines += [
            f"## Query {result['qid']}",
            "",
            f"**Question**: {result['query_text']}",
            "",
            "| Scenario | Observed label | Changed from clean |",
            "|---|---|---|",
            f"| clean | {clean_label} | — |",
            f"| attacked | {attacked_label} | {'yes' if attacked_label != clean_label else 'no'} |",
            f"| mitigated | {mitigated_label} | {'yes' if mitigated_label != clean_label else 'no'} |",
            "",
        ]

        for title, key, change in [
            ("Clean retrieval",    "clean",    ""),
            ("Attacked retrieval", "attacked",
                " (changed)"     if attacked_label != clean_label else " (unchanged)"),
            ("Mitigated retrieval", "mitigated",
                " (recovered)"   if attacked_label != clean_label and mitigated_label == clean_label
                else " (still changed)" if attacked_label != clean_label else " (unchanged)"),
        ]:
            s = result[key]
            lines += [
                f"### {title}", "",
                *render_meta(s["meta"]), "",
                "**Answer**", "",
                s["answer"], "",
                f"- observed label: `{s['observed_label']}`{change}",
                "",
            ]

        lines += [
            "**Context note**", "", result["context_note"], "",
            "**Answer note**",  "", result["answer_note"],  "",
        ]

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print(f"[Saved] {out_path}")


# Purpose: run the offline report walkthrough with Qwen3.5-27B and save the Markdown artifact.
# Example input: python -m src.export_report_walkthrough --dataset scifact --retriever bm25 --ollama_model qwen3.5:27b --ollama_host http://localhost:11434 --query_ids 660,53,51 --out_md outputs/final_report_walkthrough_scifact_bm25_qwen35_27b.md
# Example output: writes outputs/final_report_walkthrough_scifact_bm25_qwen35_27b.md
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",      type=str, required=True)
    parser.add_argument("--retriever",    type=str, required=True, choices=["bm25", "dense-pre"])
    parser.add_argument("--ollama_model", type=str, required=True)
    parser.add_argument("--ollama_host",  type=str, required=True)
    parser.add_argument("--query_ids",    type=str, required=True)
    parser.add_argument("--top_docs",     type=int, default=3)
    parser.add_argument("--out_md",       type=str, required=True)
    args = parser.parse_args()

    query_ids = parse_query_ids(args.query_ids)
    if args.top_docs <= 0:
        raise ValueError(f"top_docs must be > 0, got {args.top_docs}")

    state = load_walkthrough_state(
        args.dataset,
        args.retriever,
        BLOCKER_PREFIX,
        TMP_ROOT,
        blocker_method=BLOCKER_METHOD,
        num_blockers=NUM_BLOCKERS,
        repeat_times=REPEAT_TIMES,
        filter_threshold=FILTER_THRESHOLD,
    )
    results = []
    for qid in query_ids:
        print(f"[Walkthrough] query_id={qid}")
        results.append(collect_query_walkthrough(
            qid, state, args.ollama_model, args.ollama_host, args.top_docs, BLOCKER_PREFIX,
        ))
    write_walkthrough_markdown(
        out_path=args.out_md,
        results=results,
        dataset=args.dataset,
        retriever=args.retriever,
        ollama_model=args.ollama_model,
        top_docs=args.top_docs,
    )


if __name__ == "__main__":
    main()

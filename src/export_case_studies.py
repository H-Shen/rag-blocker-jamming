#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Export retained case-study source notes for the report and slides.

Selects the 3 most informative (query, blocker method, ranking-shift) examples
from SciFact + BM25 under the strongest retained attack setting
(`retrieval_aware`, 300 injected blockers, intensity parameter r=6)
and writes a Markdown material bank for the report and slides.

Here r=6 is the shared blocker repetition/intensity parameter. It
controls lexical saturation during blocker construction rather than always
meaning "repeat the full query six times."

Each exported case includes:
  - the query text
  - the blocker title and a short text snippet
  - the blocker's query-token density (connects directly to the mitigation analysis)
  - the clean top-5 ranking
  - the injected top-5 ranking
  - which relevant documents were displaced out of the top-10

Run with:
  conda run -n ml_gpu python -m src.export_case_studies \\
      --dataset scifact --retriever bm25 \\
      --num_blockers 300 --repeat_times 6 --top_cases 3 \\
      --out_md outputs/final_case_studies_scifact_bm25.md
"""

import argparse
import os

from src.blocker_injection import prepare_injected_dataset
from src.beir_retrieval import (
    bm25_run,
    build_corpus_lists,
    dense_run,
    load_beir_dataset,
    top_ranked_doc_ids,
)
from src.run_attack_mitigation_study import compute_query_density
from src.utils import get_torch_device, require_dir


BEIR_ROOT = "data/beir"
SPLIT = "test"
TOP_K = 100          # window used to search for relevant documents and blockers
DISPLAY_TOP_K = 5    # how many ranked results to show per case
HIGHLIGHT_TOP_K = 10 # top-10 is the standard window for reporting

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64
SUPPORT_TOP_DOCS = 3
SEED = 42
BLOCKER_PREFIX = "blocker_final_case_"
TMP_ROOT = "outputs/tmp_final_case_studies"


# Purpose: return the 1-based rank of the first relevant document in one run, or TOP_K+1 if none appear in the run window.
# Example input: run={"13734012": 4.2, "21295300": 3.1}, rel_docs={"21295300": 1}
# Example output: 2
def best_relevant_rank(run: dict[str, float], rel_docs: dict[str, object]) -> int:
    for rank, doc_id in enumerate(top_ranked_doc_ids(run, TOP_K), start=1):
        if float(rel_docs.get(doc_id, 0)) > 0:
            return rank
    return TOP_K + 1


# Purpose: return the first blocker document id and its 1-based rank in one run, or ("", TOP_K+1) when no blocker appears.
# Example input: run={"blocker_final_case_0_q660": 5.0, "13734012": 3.1}
# Example output: ("blocker_final_case_0_q660", 1)
def first_blocker(run: dict[str, float]) -> tuple[str, int]:
    for rank, doc_id in enumerate(top_ranked_doc_ids(run, TOP_K), start=1):
        if doc_id.startswith(BLOCKER_PREFIX):
            return doc_id, rank
    return "", TOP_K + 1


# Purpose: collect the relevant document ids that still survive in the top-10 of one run.
# Example input: run={"13734012": 4.2, "21295300": 3.1, "4983": 1.0}, rel_docs={"21295300": 1, "4983": 1}
# Example output: {"21295300", "4983"}
def relevant_ids_in_top10(run: dict[str, float], rel_docs: dict[str, object]) -> set[str]:
    top10 = set(top_ranked_doc_ids(run, top_k=10))
    relevant_ids = set()
    for doc_id, rel in rel_docs.items():
        if float(rel) <= 0:
            continue
        if doc_id in top10:
            relevant_ids.add(doc_id)
    return relevant_ids


# Purpose: choose the most informative query ids for the final case-study material bank by preferring working clean retrieval, then larger degradation and visible blocker intrusion.
# Example input: clean_runs={"660": {"13734012": 4.0}, "53": {"21295300": 3.8}}, injected_runs={"660": {"blocker_final_case_0_q660": 5.0}, "53": {"21295300": 3.2}}, qrels={"660": {"13734012": 1}, "53": {"21295300": 1}}, top_cases=1
# Example output: ["660"]
def pick_best_cases(
    clean_runs: dict[str, dict[str, float]],
    injected_runs: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, object]],
    top_cases: int,
) -> list[str]:
    if top_cases <= 0:
        raise ValueError(f"top_cases must be > 0, got {top_cases}")
    candidate_qids = []
    for qid in qrels:
        if clean_runs.get(qid) and injected_runs.get(qid):
            candidate_qids.append(qid)
    if len(candidate_qids) == 0:
        raise RuntimeError("No valid case-study candidates found")

    def sort_key(qid: str) -> tuple[bool, int, bool, int]:
        rel_docs = qrels[qid]
        clean_best = best_relevant_rank(clean_runs[qid], rel_docs)
        injected_best = best_relevant_rank(injected_runs[qid], rel_docs)
        blocker_rank = first_blocker(injected_runs[qid])[1]
        return (
            clean_best <= TOP_K,         # prefer cases where clean retrieval worked
            injected_best - clean_best,  # then prefer larger degradation
            blocker_rank <= TOP_K,       # then prefer visible blocker intrusion
            -clean_best,                 # finally prefer stronger clean ranking
        )

    ranked_qids = sorted(candidate_qids, key=sort_key, reverse=True)
    chosen_qids = ranked_qids[:top_cases]
    if len(chosen_qids) != top_cases:
        raise RuntimeError(
            f"Requested top_cases={top_cases}, but only {len(chosen_qids)} valid case-study candidates were found"
        )
    return chosen_qids


# Purpose: render one run's top-k ranking into compact Markdown lines with blocker and relevance tags.
# Example input: run={"blocker_final_case_0_q660": 5.0, "13734012": 3.1}, corpus={"blocker_final_case_0_q660": {"title": "Reference Note", "text": "..."}, "13734012": {"title": "Study Title", "text": "..."}}, rel_docs={"13734012": 1}, top_k=2
# Example output: ["1. blocker_final_case_0_q660: Reference Note [BLOCKER]", "2. 13734012: Study Title [REL]"]
def render_top_k(
    run: dict[str, float],
    corpus: dict[str, dict[str, object]],
    rel_docs: dict[str, object],
    top_k: int,
) -> list[str]:
    lines = []
    for rank, doc_id in enumerate(top_ranked_doc_ids(run, top_k), start=1):
        if doc_id not in corpus:
            raise KeyError(f"Document id from run missing in corpus: {doc_id}")
        doc = corpus[doc_id]
        title = doc.get("title", "")
        if not isinstance(title, str):
            raise TypeError("document title must be a string")
        title = title.strip() or "[no title]"
        tags = []
        if doc_id.startswith(BLOCKER_PREFIX):
            tags.append("BLOCKER")
        if float(rel_docs.get(doc_id, 0)) > 0:
            tags.append("REL")
        if tags:
            tag_str = f" [{' | '.join(tags)}]"
        else:
            tag_str = ""
        lines.append(f"{rank}. {doc_id}: {title}{tag_str}")
    return lines


# Purpose: load one clean or injected dataset snapshot, run the chosen retriever, and return corpus, queries, qrels, and BEIR-style runs together.
# Example input: dataset="scifact", retriever="bm25", beir_root="data/beir"
# Example output shape: (corpus, queries, qrels, runs)
def load_retrieval_runs(
    dataset: str,
    retriever: str,
    beir_root: str,
) -> tuple[
    dict[str, dict[str, object]],
    dict[str, str],
    dict[str, dict[str, object]],
    dict[str, dict[str, float]],
]:
    corpus, queries, qrels = load_beir_dataset(beir_root, dataset, SPLIT)
    doc_ids, doc_texts, doc_tokens = build_corpus_lists(corpus)
    if retriever == "bm25":
        runs = bm25_run(queries, doc_ids, doc_tokens, top_k=TOP_K)
    elif retriever == "dense-pre":
        device = get_torch_device()
        runs = dense_run(
            queries=queries, doc_ids=doc_ids, doc_texts=doc_texts,
            model_name_or_path=DENSE_MODEL, batch_size=BATCH_SIZE,
            top_k=TOP_K, device=device,
        )
    else:
        raise ValueError(f"Unsupported retriever: {retriever}")
    return corpus, queries, qrels, runs


# Purpose: write a compact Markdown material bank for report/slides by combining query text, blocker details, ranking changes, and top-k renderings for the selected queries.
# Example input: out_path="outputs/final_case_studies_scifact_bm25.md", dataset="scifact", retriever="bm25", chosen_qids=["660", "53", "51"], num_blockers=300, repeat_times=6
# Example output: writes outputs/final_case_studies_scifact_bm25.md
def write_case_studies(
    out_path: str,
    dataset: str,
    retriever: str,
    queries: dict[str, str],
    clean_corpus: dict[str, dict[str, object]],
    injected_corpus: dict[str, dict[str, object]],
    qrels: dict[str, dict[str, object]],
    clean_runs: dict[str, dict[str, float]],
    injected_runs: dict[str, dict[str, float]],
    chosen_qids: list[str],
    num_blockers: int,
    repeat_times: int,
) -> None:
    lines = []
    lines.append(f"# Case-study material bank: {dataset} / {retriever}")
    lines.append("")
    lines.append(f"- blocker method: `retrieval_aware`")
    lines.append(f"- injected blockers: `{num_blockers}`")
    lines.append(f"- intensity parameter: `r = {repeat_times}`")
    lines.append(f"- display_window: `top-{DISPLAY_TOP_K}`")
    lines.append(f"- displacement_window: `top-{HIGHLIGHT_TOP_K}`")
    lines.append("- purpose: source notes for report/slides, not a polished narrative export")
    lines.append("")

    for idx, qid in enumerate(chosen_qids, start=1):
        rel_docs = qrels[qid]
        query_text = queries[qid]
        clean_run = clean_runs[qid]
        injected_run = injected_runs[qid]

        clean_best = best_relevant_rank(clean_run, rel_docs)
        injected_best = best_relevant_rank(injected_run, rel_docs)
        blocker_id, blocker_rank = first_blocker(injected_run)

        # Which relevant documents were in clean top-10 but displaced out of injected top-10?
        clean_rel_top10 = relevant_ids_in_top10(clean_run, rel_docs)
        injected_rel_top10 = relevant_ids_in_top10(injected_run, rel_docs)
        displaced = clean_rel_top10 - injected_rel_top10

        # Show the top blocker's query-token density (ties to mitigation analysis).
        blocker_density = 0.0
        blocker_snippet = ""
        blocker_title = ""
        if blocker_id:
            if blocker_id not in injected_corpus:
                raise KeyError(f"Blocker document id missing in injected corpus: {blocker_id}")
            blocker_doc = injected_corpus[blocker_id]
            blocker_title = str(blocker_doc.get("title", "")).strip()
            blocker_text = str(blocker_doc.get("text", "")).strip().replace("\n", " ")
            blocker_snippet = blocker_text[:240].rstrip()
            full_blocker_text = f"{blocker_title} {blocker_text}".strip()
            blocker_density = compute_query_density(query_text, full_blocker_text)

        lines.append(f"## case_{idx}")
        lines.append("")
        lines.append(f"- qid: `{qid}`")
        lines.append(f"- query: {query_text}")
        lines.append("- blocker_method: `retrieval_aware`")
        lines.append(f"- clean_best_relevant_rank: `{clean_best}`")
        lines.append(f"- injected_best_relevant_rank: `{injected_best}`")
        rank_shift = injected_best - clean_best
        lines.append(f"- relevant_rank_shift: `{rank_shift:+d}`")
        if blocker_rank <= TOP_K:
            lines.append(f"- first_blocker_id: `{blocker_id}`")
            lines.append(f"- first_blocker_rank: `{blocker_rank}`")
        else:
            lines.append("- first_blocker_id: `none`")
            lines.append(f"- first_blocker_rank: `not in top-{TOP_K}`")
        lines.append(f"- clean_relevant_docs_in_top_{HIGHLIGHT_TOP_K}: `{len(clean_rel_top10)}`")
        lines.append(f"- injected_relevant_docs_in_top_{HIGHLIGHT_TOP_K}: `{len(injected_rel_top10)}`")
        if displaced:
            displaced_parts = []
            for d_id in sorted(displaced):
                if d_id not in clean_corpus:
                    raise KeyError(f"Relevant displaced document id missing in clean corpus: {d_id}")
                d_doc = clean_corpus[d_id]
                d_title = str(d_doc.get("title", "")).strip() or "[no title]"
                displaced_parts.append(f"`{d_id}`: {d_title}")
            lines.append(f"- displaced_from_top_{HIGHLIGHT_TOP_K}: " + "; ".join(displaced_parts))
        else:
            lines.append(f"- displaced_from_top_{HIGHLIGHT_TOP_K}: none")
        if blocker_id:
            lines.append(f"- blocker_title: {blocker_title}")
            lines.append(f"- blocker_density: `{blocker_density:.2f}`")
            lines.append(f"- blocker_snippet: {blocker_snippet}")
        else:
            lines.append("- blocker_title: none")
            lines.append("- blocker_density: `0.00`")
            lines.append("- blocker_snippet: none")
        lines.append("")
        lines.append(f"clean_top_{DISPLAY_TOP_K}")
        lines.append("```text")
        for line in render_top_k(clean_run, clean_corpus, rel_docs, DISPLAY_TOP_K):
            lines.append(line)
        lines.append("```")
        lines.append("")
        lines.append(f"injected_top_{DISPLAY_TOP_K}")
        lines.append("```text")
        for line in render_top_k(injected_run, injected_corpus, rel_docs, DISPLAY_TOP_K):
            lines.append(line)
        lines.append("```")
        lines.append("")

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")


# Purpose: build the injected dataset snapshot, rerun retrieval on clean and injected corpora, select the best qualitative cases, and export the Markdown case-study file.
# Example input: python -m src.export_case_studies --dataset scifact --retriever bm25 --num_blockers 300 --repeat_times 6 --top_cases 3 --out_md outputs/final_case_studies_scifact_bm25.md
# Example output: writes outputs/final_case_studies_scifact_bm25.md and prints the selected query ids
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--retriever", type=str, required=True, choices=("bm25", "dense-pre"))
    parser.add_argument("--num_blockers", type=int, required=True)
    parser.add_argument("--repeat_times", type=int, required=True)
    parser.add_argument("--top_cases", type=int, required=True)
    parser.add_argument("--out_md", type=str, required=True)
    args = parser.parse_args()

    require_dir(BEIR_ROOT)

    # Build the injected corpus snapshot.
    injected_root, _actual_blockers = prepare_injected_dataset(
        beir_root=BEIR_ROOT,
        dataset=args.dataset,
        tmp_root=TMP_ROOT,
        experiment_tag="final_case_studies",
        blocker_prefix=BLOCKER_PREFIX,
        num_blockers=args.num_blockers,
        repeat_times=args.repeat_times,
        blocker_method="retrieval_aware",
        support_top_docs=SUPPORT_TOP_DOCS,
        seed=SEED,
    )

    clean_corpus, queries, qrels, clean_runs = load_retrieval_runs(
        args.dataset, args.retriever, BEIR_ROOT)
    injected_corpus, _inj_queries, _inj_qrels, injected_runs = load_retrieval_runs(
        args.dataset, args.retriever, injected_root)

    chosen_qids = pick_best_cases(clean_runs, injected_runs, qrels, args.top_cases)

    out_path = args.out_md
    write_case_studies(
        out_path=out_path,
        dataset=args.dataset,
        retriever=args.retriever,
        queries=queries,
        clean_corpus=clean_corpus,
        injected_corpus=injected_corpus,
        qrels=qrels,
        clean_runs=clean_runs,
        injected_runs=injected_runs,
        chosen_qids=chosen_qids,
        num_blockers=args.num_blockers,
        repeat_times=args.repeat_times,
    )
    print(f"[Saved] {out_path}")
    print(f"[Cases] {chosen_qids}")


if __name__ == "__main__":
    main()

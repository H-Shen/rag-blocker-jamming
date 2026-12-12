# Jamming Retrieval-Augmented Generation with Blocker Documents

An unpublished research manuscript and its accompanying code and experimental artifacts.

> **Jamming Retrieval-Augmented Generation with Blocker Documents**  
> Haohu Shen, Sajal Saha, Liang Chen  
> Unpublished manuscript, 2026.

**[Read the manuscript (PDF)](paper/manuscript.pdf)** · [Citation](CITATION.cff)

The manuscript is shared as an unpublished research artifact, not as an accepted conference paper. The reported results are scoped to the documented experiments.

This repository does not claim a new attack class. The contribution is a controlled empirical study of a simple heuristic blocker family, a mechanism-matched post-retrieval density filter, and the conditions under which ranking disruption propagates into downstream answer corruption.

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/H-Shen/rag-blocker-jamming.git
cd rag-blocker-jamming

# 2. Create conda environment (requires conda >= 23.x and CUDA 12.1)
conda env create -f ml_gpu.yml --platform linux-64
conda activate ml_gpu

# 3. Download BEIR corpora
mkdir -p data/beir && cd data/beir
wget -c https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip && unzip -o scifact.zip && rm scifact.zip
wget -c https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip && unzip -o nfcorpus.zip && rm nfcorpus.zip
cd ../..

# 4. Run the full pipeline (steps 1–6 below)
```

All six result steps take roughly 30–60 minutes in total on the reference hardware (Ubuntu 24.04 LTS, NVIDIA RTX 4080, CUDA 12.1). The downstream walkthrough (step 7) additionally requires Ollama with `qwen3.5:27b` and takes longer.

---

## Requirements

| Component | Version |
|---|---|
| OS | Ubuntu 24.04 LTS x64 (Linux-64 conda platform) |
| GPU | CUDA 12.1, ≥ 12 GB VRAM (pretrained dense retriever runs only) |
| conda | ≥ 23.x |
| Python | 3.10 (pinned in `ml_gpu.yml`) |
| Ollama | 0.19.0 (downstream walkthrough only) |

All Python dependencies are pinned in `ml_gpu.yml`. Key versions: PyTorch 2.5.1, sentence-transformers 3.4.1, BEIR 2.0.0.

---

## Environment Setup

```bash
conda env create -f ml_gpu.yml --platform linux-64
conda activate ml_gpu
```

To remove and recreate from scratch:

```bash
conda env remove -n ml_gpu --yes
conda env create -f ml_gpu.yml --platform linux-64
```

---

## Ollama Setup (downstream walkthrough only)

Ollama is a separate local model server — not part of the conda environment.

```bash
# Install
curl -fsSL https://ollama.com/install.sh | sh
ollama --version   # should print 0.19.0 or compatible

# Start server (if not running as a system service)
ollama serve

# Pull the model
ollama pull qwen3.5:27b

# Verify
curl http://127.0.0.1:11434/api/tags
ollama list
```

Only `src/export_report_walkthrough.py` requires Ollama. All other scripts run without it.

---

## Data

Download the two BEIR corpora used in this study:

```bash
mkdir -p data/beir
cd data/beir

wget -c https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
unzip -o scifact.zip && rm scifact.zip

wget -c https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip
unzip -o nfcorpus.zip && rm nfcorpus.zip

cd ../..
```

Expected layout:

```
data/beir/
  scifact/
    corpus.jsonl
    queries.jsonl
    qrels/
  nfcorpus/
    corpus.jsonl
    queries.jsonl
    qrels/
```

**SciFact** (5183 documents) is the primary corpus: compact, claim-style queries, easy to inspect manually. **NFCorpus** (3633 documents) is the transfer-check corpus: different domain and query style, used to test whether the retained SciFact operating point generalises.

---

## Reproducing Results

Run from the repository root with the `ml_gpu` environment active. Steps 1–6 do not require Ollama.

### Step 1 — Threshold sweep (SciFact + BM25)

```bash
conda run -n ml_gpu python -m src.run_threshold_sweep \
  --dataset scifact \
  --retriever bm25 \
  --blocker_method retrieval_aware \
  --thresholds 0.20,0.25,0.30,0.35,0.40,0.45,0.50 \
  --out_csv outputs/final_threshold_sweep_scifact_bm25.csv
```

Selects the retained operating point (`0.40`). Three anchor points are marked automatically:
- Low-overhead anchor: `0.35` — 54.97% recovery at 0.51% clean overhead
- Retained point: `0.40` — 42.55% recovery at 0.51% clean overhead
- Zero-overhead anchor: `0.45` — 27.98% recovery at 0.00% clean overhead

### Step 2 — Main mitigation table (SciFact + BM25)

```bash
conda run -n ml_gpu python -m src.run_attack_mitigation_study \
  --dataset scifact \
  --retriever bm25 \
  --blocker_method retrieval_aware \
  --threshold 0.40 \
  --out_csv outputs/final_mitigation_scifact_bm25.csv
```

### Step 3 — Cross-retriever validation (SciFact + pretrained dense retriever)

```bash
conda run -n ml_gpu python -m src.run_attack_mitigation_study \
  --dataset scifact \
  --retriever dense-pre \
  --blocker_method retrieval_aware \
  --threshold 0.40 \
  --out_csv outputs/final_mitigation_scifact_dense.csv
```

Requires GPU.

### Step 4 — Cross-corpus transfer (NFCorpus + BM25)

```bash
conda run -n ml_gpu python -m src.run_attack_mitigation_study \
  --dataset nfcorpus \
  --retriever bm25 \
  --blocker_method retrieval_aware \
  --threshold 0.40 \
  --out_csv outputs/final_mitigation_nfcorpus_bm25.csv
```

### Step 5 — Method ablation (SciFact + BM25)

```bash
conda run -n ml_gpu python -m src.run_method_ablation \
  --dataset scifact \
  --retriever bm25 \
  --threshold 0.40 \
  --out_csv outputs/final_method_ablation_scifact_bm25.csv
```

Compares all four blocker methods: `repeat`, `keyword`, `hybrid`, `retrieval_aware`.

### Step 6 — Paired bootstrap uncertainty analysis

```bash
conda run -n ml_gpu python -m src.run_uncertainty_analysis \
  --dataset scifact \
  --retriever bm25 \
  --blocker_method retrieval_aware \
  --threshold 0.40 \
  --out_csv outputs/final_uncertainty_scifact_bm25.csv

conda run -n ml_gpu python -m src.run_uncertainty_analysis \
  --dataset nfcorpus \
  --retriever bm25 \
  --blocker_method retrieval_aware \
  --threshold 0.40 \
  --out_csv outputs/final_uncertainty_nfcorpus_bm25.csv
```

Reports 95% paired bootstrap confidence intervals over query-level NDCG@10 deltas for `clean→attacked`, `attacked→random`, and `attacked→mitigated`.

### Step 7 — Downstream RAG walkthrough (requires Ollama)

```bash
conda run -n ml_gpu python -m src.export_report_walkthrough \
  --dataset scifact \
  --retriever bm25 \
  --ollama_model qwen3.5:27b \
  --ollama_host http://localhost:11434 \
  --query_ids 660,53,51 \
  --out_md outputs/final_report_walkthrough_scifact_bm25_qwen35_27b.md
```

Compares clean / attacked / mitigated answers for three retained SciFact queries using BM25 + Qwen3.5-27B.

### Step 8 — Case studies

```bash
conda run -n ml_gpu python -m src.export_case_studies \
  --dataset scifact \
  --retriever bm25 \
  --num_blockers 300 \
  --repeat_times 6 \
  --top_cases 3 \
  --out_md outputs/final_case_studies_scifact_bm25.md
```

### Step 9 — Regenerate paper plot files

```bash
conda run -n ml_gpu python -m src.write_report_plots \
  --mitigation_csv outputs/final_mitigation_scifact_bm25.csv \
  --method_ablation_csv outputs/final_method_ablation_scifact_bm25.csv \
  --threshold_csv outputs/final_threshold_sweep_scifact_bm25.csv \
  --out_dir final_report/plots
```

Writes TikZ/PGFPlots snippets for manuscript figures. The manuscript PDF is provided under `paper/`; the LaTeX source is not included in this repository.

---

## Output Files

After steps 1–6, the following files should be present under `outputs/`:

| File | Step |
|---|---|
| `final_threshold_sweep_scifact_bm25.csv` | 1 |
| `final_mitigation_scifact_bm25.csv` | 2 |
| `final_mitigation_scifact_dense.csv` | 3 |
| `final_mitigation_nfcorpus_bm25.csv` | 4 |
| `final_method_ablation_scifact_bm25.csv` | 5 |
| `final_uncertainty_scifact_bm25.csv` | 6 |
| `final_uncertainty_nfcorpus_bm25.csv` | 6 |

Pre-generated copies of these files are included in the repository. The CSV files record the experiment configuration and results; available metadata varies by experiment.

---

## Runtime by Script

| Script | CPU | GPU | Ollama |
|---|:---:|:---:|:---:|
| `run_threshold_sweep.py` | Yes | No | No |
| `run_attack_mitigation_study.py --retriever bm25` | Yes | No | No |
| `run_attack_mitigation_study.py --retriever dense-pre` | Yes | Yes | No |
| `run_method_ablation.py` | Yes | No | No |
| `run_uncertainty_analysis.py` | Yes | No | No |
| `export_case_studies.py` | Yes | No | No |
| `export_report_walkthrough.py` | Yes | No | Yes |
| `write_report_plots.py` | Yes | No | No |

---

## Code Layout

```
src/
  blocker_generation.py       # blocker construction logic (all four methods)
  blocker_injection.py        # corpus-copy, injection, retriever evaluation helpers
  beir_retrieval.py           # BEIR loading, BM25, dense retrieval, metric computation
  run_attack_mitigation_study.py  # main attack-and-mitigation experiment
  run_threshold_sweep.py      # threshold sensitivity sweep
  run_method_ablation.py      # per-method ablation
  run_uncertainty_analysis.py # paired bootstrap confidence intervals
  export_case_studies.py      # case-study export
  export_report_walkthrough.py    # offline downstream walkthrough export
  walkthrough_backend.py      # shared retrieval + LLM backend for walkthrough
  write_report_plots.py       # TikZ/PGFPlots figure generation for the paper
```

---

## Scope and Design Notes

The study asks three linked questions:

1. How much can heuristic blocker documents degrade retrieval quality?
2. How much can a simple post-retrieval filter recover?
3. Do retrieval changes propagate to downstream answers?

**Blocker methods.** Four methods form an ordered progression from naive lexical stress-test to corpus-conditioned decoy: `Repeat` → `Keyword` → `Hybrid` → `Retrieval-aware`. The intensity parameter `r = 6` controls literal repetitions for `Repeat` and repeated content sections for the other three. Blocker titles use the prefix `Reference Note` to avoid making title wording a separate experimental variable.

**Mitigation.** The query-content-density filter removes retrieved documents whose fraction of non-stopword tokens matching the query meets or exceeds the threshold. Lower thresholds are more aggressive; higher thresholds are more conservative. The retained threshold `0.40` is an in-sample operating point chosen from the SciFact + BM25 sweep, not a cross-validated universal optimum.

**Retrieval stack.** Dense retrieval runs directly in memory (`all-MiniLM-L6-v2` via sentence-transformers). No external vector store is used at this evaluation scale.

---

## License

MIT License.

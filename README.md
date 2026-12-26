# errcluster

**Auto-Failure Clustering & Error Analyst for ML / LLM Evals**

[![CI](https://github.com/advikannad78-hash/errcluster/actions/workflows/ci.yml/badge.svg)](https://github.com/advikannad78-hash/errcluster/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Zero Core Deps](https://img.shields.io/badge/dependencies-zero%20core-brightgreen.svg)](#installation)

`errcluster` turns raw evaluation failure logs (`JSONL`, `JSON`, `CSV`, `TSV`) into clustered, labeled root-cause diagnoses with actionable prompt/pipeline fix hints, confusion matrices, run-to-run regression diffs, and a **zero-CDN interactive HTML report**.

The core engine runs entirely on the Python standard library — with optional `numpy` / `scikit-learn` acceleration when installed (`pip install "errcluster[ml]"`).

---

## Features

- **Flexible log ingestion:** Normalizes `id`, `prompt`/`input`/`query`, `prediction`/`output`/`response`, `expected`/`reference`/`label`/`gold`, `score`/`passed`, `latency_ms`, `model`, and arbitrary `metadata` from JSONL, JSON, CSV, or TSV.
- **TF-IDF + character n-gram vectorization:** Combines word `(1, 2)`-grams and character `(3, 5)`-grams with zero-crash pure-Python sparse vectors (or optional scikit-learn backend).
- **K-means++ with auto-K silhouette selection:** Multi-restart deterministic k-means++ automatically chooses optimal cluster count `K` using cosine silhouette score (or accepts a fixed `-k`).
- **Root-cause failure taxonomy:** Classifies failures into actionable categories with confidence scores, evidence tags, severity tiers, and tailored fix hints:
  - `empty_output` · `json_format_break` · `refusal` · `truncation` · `retrieval_miss` · `numeric_error` · `class_confusion` · `hallucination` · `reasoning_mismatch` · `unknown`
- **Distinctive cluster labeling:** Uses centroid contrast (c-TF-IDF style) word terms plus dominant failure mode and nearest-to-centroid representative example IDs.
- **Classification confusion matrix:** Automatically computes confusion matrix, accuracy, macro/micro precision/recall/F1, and top confused label pairs when discrete class labels are present.
- **Run-to-run comparison (`compare`):** Aligns baseline vs candidate runs by `id`, matches failure clusters via TF-IDF similarity + Jaccard ID overlap, and classifies clusters as **FIXED**, **IMPROVED**, **PERSISTENT**, **REGRESSED**, or **NEW**.
- **Self-contained interactive HTML reports (zero CDN):** Works completely offline with no external scripts, fonts, or stylesheets.

---

## Installation

### Editable / local install (zero required dependencies)

```bash
git clone https://github.com/advikannad78-hash/errcluster.git
cd errcluster
pip install -e .
```

### Optional `numpy` + `scikit-learn` backend

```bash
pip install -e ".[ml]"
```

### Development dependencies (`pytest`, `ruff`)

```bash
pip install -e ".[dev]"
```

---

## Quickstart

### 1. Run the built-in demo

Generates realistic **synthetic/illustrative** LLM and classifier eval datasets plus interactive HTML, JSON, and Markdown reports:

```bash
errcluster demo --out-dir ./errcluster_demo
```

Generated artifacts:
- `report.html` — Interactive LLM eval failure report
- `classifier_report.html` — Interactive classifier report with confusion matrix
- `comparison_report.html` — Interactive baseline vs candidate regression diff
- `report.json`, `summary.md`, `comparison.md`
- `llm_eval_failures.jsonl`, `baseline_eval.jsonl`, `candidate_eval.jsonl`, `classifier_eval.csv`

> **Note on sample data:** All files under `examples/` and produced by `errcluster demo` are **synthetic/illustrative** datasets crafted to demonstrate failure clustering, taxonomy classification, confusion matrices, and regression diffs. They do not represent benchmarks of real commercial models.

### 2. Analyze your own eval log

```bash
errcluster analyze examples/llm_eval_failures.jsonl \
  --out report.html \
  --json-out report.json \
  --markdown-out summary.md
```

Force a specific number of clusters or backend:

```bash
errcluster analyze examples/classifier_eval.csv \
  -k 4 \
  --backend pure \
  --out classifier_report.html
```

### 3. Compare baseline vs candidate runs

```bash
errcluster compare examples/baseline_eval.jsonl examples/candidate_eval.jsonl \
  --out comparison_report.html \
  --markdown-out comparison.md \
  --json-out comparison.json
```

---

## CLI Reference

### `errcluster analyze <input>`

| Flag | Default | Description |
| --- | --- | --- |
| `--format` | auto | Input format override: `jsonl`, `json`, `csv`, `tsv` |
| `--out` | `None` | Write self-contained interactive HTML report |
| `--json-out` | `None` | Write structured JSON analysis payload |
| `--markdown-out` | `None` | Write GitHub-ready Markdown summary |
| `--threshold` | `0.5` | Score cutoff below which records count as failures |
| `-k`, `--clusters` | auto | Fix exact cluster count instead of silhouette auto-K |
| `--k-min` | `2` | Minimum K for auto-K silhouette search |
| `--k-max` | `8` | Maximum K for auto-K silhouette search |
| `--backend` | `auto` | Compute backend: `auto`, `pure`, or `sklearn` |
| `--seed` | `42` | Deterministic random seed |
| `--max-reps` | `3` | Representative examples flagged per cluster |
| `--confusion` | `false` | Force confusion matrix calculation |
| `--title` | auto | Custom HTML report title |

### `errcluster compare <baseline> <candidate>`

| Flag | Default | Description |
| --- | --- | --- |
| `--format` | auto | Input format override |
| `--out` | `None` | Write interactive comparison HTML report |
| `--json-out` | `None` | Write structured JSON diff |
| `--markdown-out` | `None` | Write GitHub-ready Markdown comparison table |
| `--threshold` | `0.5` | Score cutoff for failure detection |
| `-k`, `--clusters` | auto | Fix K for both runs |
| `--k-min` / `--k-max` | `2` / `8` | Auto-K silhouette search range |
| `--backend` | `auto` | `auto`, `pure`, or `sklearn` |
| `--seed` | `42` | Deterministic random seed |

### `errcluster demo`

| Flag | Default | Description |
| --- | --- | --- |
| `--out-dir` | `errcluster_demo` | Output directory for sample datasets and reports |
| `--backend` | `auto` | `auto`, `pure`, or `sklearn` |

---

## Interactive HTML Report Preview

Every generated HTML report is a single offline file containing:
1. **KPI strip:** Total evaluated, failure/pass rate, auto-selected `K` & silhouette score, average score, and latency `p50 / p95`.
2. **Interactive SVG Cluster Map:** 2D projection (double-centered cosine Gram MDS in pure Python, or TruncatedSVD with `sklearn`). Hover for tooltips, click any point or chip to filter that cluster; representative centroid examples are outlined.
3. **Severity & Failure Mode Bars + Auto-K Silhouette Chart:** Instant visibility into critical issues (`empty_output`, `json_format_break`) and why `K` was selected.
4. **Confusion Matrix Heatmap (when labels are present):** Diagonal-green / off-diagonal-red matrix with accuracy, macro/micro F1, and top confused pairs.
5. **Cluster Breakdown Cards:** Distinctive keywords, representative IDs, and tailored prompt/pipeline remediation hints.
6. **Filterable Failure Explorer:** Live search plus dropdowns for cluster, failure mode, severity, model, and representatives-only. Expand any row for **word-level prediction vs expected diff highlighting**, evidence tags, and fix hints.
7. **One-click Utilities:** Copyable Markdown summary modal, JSON download button, and persistent dark/light theme toggle.

---

## Architecture

```text
src/errcluster/
├── models.py       # Typed dataclasses (EvalRecord, ClusterInfo, AnalysisReport, ComparisonReport)
├── loader.py       # JSONL / JSON / CSV / TSV ingestion with flexible field aliases
├── vectorize.py    # Pure-Python sparse TF-IDF (word + char n-grams) + optional sklearn helper
├── clustering.py   # Multi-restart k-means++, auto-K cosine silhouette, deterministic 2D MDS
├── taxonomy.py     # Root-cause mode classifier, severity scoring, evidence tags, fix hints
├── labeling.py     # Distinctive c-TF-IDF contrast labeling & centroid-nearest representatives
├── metrics.py      # Latency percentiles, model breakdown, confusion matrix + P/R/F1
├── analyzer.py     # High-level analysis orchestration & Markdown summary renderer
├── compare.py      # Run-to-run ID alignment & cluster diff matching (fixed/regressed/new)
├── report.py       # Self-contained zero-CDN interactive HTML/SVG report generators
├── demo.py         # Synthetic illustrative dataset generator & end-to-end demo runner
└── cli.py          # argparse entrypoint (`analyze`, `compare`, `demo`, `--version`)
```

### Python API

```python
from errcluster import analyze_file, compare_files, render_html_report, render_markdown_summary

report = analyze_file("examples/llm_eval_failures.jsonl")
print(render_markdown_summary(report))
open("report.html", "w", encoding="utf-8").write(render_html_report(report))

diff = compare_files("examples/baseline_eval.jsonl", "examples/candidate_eval.jsonl")
print(f"Pass rate delta: {diff.pass_rate_delta * 100:+.1f} pp")
print("Fixed:", diff.fixed_ids, "Regressed:", diff.regressed_ids)
```

---

## Running Tests & Lint

```bash
pytest -v
ruff check src tests
```

---

## Roadmap

- Optional dense embedding adapter (local Sentence-Transformers / Ollama embeddings) while keeping zero-dep core default.
- Custom YAML/JSON taxonomy rules for domain-specific failure modes.
- GitHub PR comment action preset for automated `errcluster compare` CI gates.
- Multi-run trend chart (track cluster counts across 3+ nightly eval snapshots).
- HDBSCAN / agglomerative clustering option for highly uneven failure densities.

---

## License

MIT © 2026 [advikannad78-hash](https://github.com/advikannad78-hash)

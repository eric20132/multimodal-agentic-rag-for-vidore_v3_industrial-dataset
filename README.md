# Multimodal Retrieval Benchmark — ViDoRe v3 Industrial

**`multimodal-retrieval-benchmark`** compares text and visual document retrieval
on ViDoRe v3 Industrial. The v0.1 benchmark evaluates native PDF text, text
embeddings, page-image embeddings, rank fusion, and visual reranking using the
same page-level relevance judgments.

The strongest tested pipeline is **EVIE-4.5B → top-20 Qwen3-VL-Reranker-8B**.
On all 283 English questions, it improves official nDCG@10 from **0.6130 to
0.6346**. This repository reports measured tradeoffs and unsuccessful experiments.
v0.1 focuses on reproducible retrieval evaluation; agentic retrieval and answer
generation are future work.

## Results

Official evaluator, **283 English questions**, searching all **5,244 pages**:

| Method | nDCG@10 ↑ | Recall@10 ↑ | Recall@50 ↑ | MRR (returned top 50) ↑ |
|---|---:|---:|---:|---:|
| EVIE-4.5B | 0.6130 | 0.6259 | 0.8199 | 0.7229 |
| EVIE + Qwen3-VL-Reranker-8B | **0.6346** | **0.6330** | 0.8199 | **0.7544** |

Only the first 20 of EVIE's top 50 pages are reranked. Consequently Recall@20
and Recall@50 remain unchanged. Recall is the fraction of labeled relevant pages
retrieved, averaged across questions; it is not the percentage of questions answered.
The reranker improves ordering more than relevant-page coverage.

Earlier **226-question development** experiments (different query population):

| Method | nDCG@10 | Recall@10 |
|---|---:|---:|
| BM25, native PDF text | 0.4739 | 0.5172 |
| BGE-M3, whole-page native text | 0.4111 | 0.4736 |
| BGE-M3, 512-token chunks / 64-token overlap | 0.4423 | 0.4989 |
| ColQwen2, page images | 0.5273 | 0.5525 |
| BGE-M3 chunks + ColQwen2, equal-weight RRF | 0.5239 | 0.5699 |
| EVIE-4.5B, page images | 0.6297 | 0.6438 |
| EVIE + Qwen3-VL-Reranker-2B | 0.6188 | 0.6410 |
| EVIE + Qwen3-VL-Reranker-8B | **0.6547** | **0.6476** |

Visual retrieval outperformed these text baselines on this dataset. Chunking,
official Markdown extraction, rank fusion and reranking did **not** consistently
improve results. See [development comparisons](reports/dev/comparison.csv),
[weighted RRF](docs/weighted-rrf.md), and [full official results](docs/official-benchmark-results.md).

## Pipeline

```mermaid
flowchart LR
    PDF[PDF pages] --> Text[Native text]
    Text --> BM25[BM25]
    Text --> BGE[BGE-M3]
    PDF --> Images[Page images]
    Images --> Visual[ColQwen2 / EVIE multi-vector index]
    Q[Question] --> Search[Exact retrieval]
    BM25 --> Search
    BGE --> Search
    Visual --> Search
    Search --> Rank[Ranked corpus IDs]
    Rank --> Rerank[Optional visual reranker: top 20]
    Rank --> Fusion[Optional RRF]
    Rerank --> Eval[Page-level evaluation]
    Fusion --> Eval
```

Visual retrieval scores each page's multiple vectors using query-to-page MaxSim;
patches are not independent search results. Every method returns page-level
`corpus_id` rankings. Qrels supply relevance labels for evaluation, never model
inputs or a rule for changing the predicted ranking.

## Try it without a GPU

Verify the committed ranking files and checksums with Python 3.12+:

```bash
python3 scripts/replay_published_results.py --check
```

This checks artifact integrity and coverage only. To **recompute the metrics**
using the pinned upstream evaluator on CPU:

```bash
uv sync --frozen
uv run python scripts/download_dataset.py --metadata-only
uv venv .venv-official-eval --python .venv/bin/python
uv pip install --python .venv-official-eval/bin/python -r requirements-official-eval.txt
uv run python scripts/official_vidore_eval.py bootstrap
uv run python scripts/replay_published_results.py
```

The replay downloads dataset metadata and evaluator source, but no PDF pages,
model weights or embeddings. It checks recomputed per-question metrics against
the published results. The main environment includes PyTorch for the broader
benchmark; replay does not use GPU compute or paid API services.

For model inference from scratch, see [reproduction steps](docs/reproduce.md).
Modal commands allocate billable resources; do not run them just to inspect results.

## Evaluation protocol

- Dataset: [ViDoRe v3 Industrial](https://huggingface.co/datasets/vidore/vidore_v3_industrial),
  revision `233d20721f4deb392a09a86cca01761adbc91157`.
- Corpus: 27 PDFs / 5,244 pages; the native-text index excludes 205 empty-text pages,
  leaving 5,039 text vectors. Visual retrieval includes all pages.
- Queries: 283 English questions out of 1,698 questions across six languages.
- Original split: 226 development / 57 heldout questions, fixed in
  [configs/industrial_english_split.json](configs/industrial_english_split.json).
  The selected method was frozen before extending to the 57 questions.
  **Those 57 have now been evaluated and are no longer an untouched test set.**
  Further tuning on these results is exploratory.
- Evaluator: upstream ViDoRe commit
  `a70f23af8bb3b33efe8a4a6c6c15a6e2d978035e`, isolated CPU execution,
  linear relevance gain; nDCG@5/10, Recall@5/10/20/50, Precision@10 and reciprocal rank.
- Published numbers are official-evaluator **ranking replay**, not an official
  leaderboard submission or end-to-end benchmark timing.

The [frozen protocol](reports/official/frozen_protocol.json) records model
revisions, input/index fingerprints and inference settings. See the
[evaluation details](docs/official-benchmark.md) for limitations and provenance.

## Latency experiment

With models and index already loaded, one L40S worker (4 CPU cores, 64 GiB host
memory) measured **7.00 s median client-observed retrieval latency** across three
warm trials of one question. Backend median was 6.87 s, including query encoding,
exact 5,244-page search, rendering 20 candidates and 8B reranking.

EVIE and the reranker stay on GPU; the approximately 20.28 GiB padded document
index stays in host RAM and is transferred in batches for FP32 MaxSim. Peak
PyTorch GPU allocation was 23.97 GiB. This measurement excludes cold starts and
generation; it does not establish P95 latency, concurrency capacity or production
readiness. See [measurements](reports/latency/single_l40s_query_0.json) and
[latency methodology](docs/query-latency.md).

## Repository guide

| Path | Purpose |
|---|---|
| `scripts/` | Extraction, indexing, search, reranking, evaluation and Modal workers |
| `configs/` | Reproducible query split |
| `reports/` | Published rankings, metrics and provenance; no document content |
| `tests/` | Input integrity, retrieval/evaluation logic and checkpoint checks |
| `docs/` | Method details, reproduction and interpretation |
| `data/` (ignored) | Local datasets, model outputs and experiment checkpoints |

Run the CPU test suite with `uv run python -m unittest discover -s tests`.
The optional upstream-evaluator integration test needs `.venv-official-eval`.
Tests do not start Modal GPU jobs or generation APIs.

## Release scope and next steps

v0.1 delivers the retrieval benchmark and reproducible scoring. A later v0.2 can
add an interactive retrieval endpoint; generation quality and agentic retrieval
need separate evaluation. Dataset files, weights, embeddings, credentials,
IDE settings and exploratory generation/API scripts are excluded from the v0.1
tree. See [release scope](docs/release-scope.md) and [artifact notes](reports/README.md).

## License and attribution

Original project code and project-authored documentation are provided under the
[MIT License](LICENSE). Third-party datasets, software and model weights retain
their own licenses; MIT does not relicense them.

This benchmark uses **ViDoRe v3 Industrial**, credited to the ViDoRe creators
and contributors. Its generated annotations, queries, qrels and related metadata
are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Original PDFs and parsed Markdown retain their publishers' terms, recorded in
the dataset's `documents_metadata["license"]` field.

See [dataset attribution and processing notes](DATASET_ATTRIBUTION.md),
[paper and dataset citations](CITATIONS.bib), and
[third-party references](THIRD_PARTY.md). No model weights or dataset pages are
redistributed here, and this independent project does not imply upstream endorsement.

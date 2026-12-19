# ColQwen2 visual retrieval

This stage uses the official Transformers-native checkpoint
`vidore/colqwen2-v1.0-hf`, pinned to
`ddc07d2317c80f75fc742b7362ee9ad1912908f9`.
References: https://huggingface.co/vidore/colqwen2-v1.0-hf and
https://huggingface.co/docs/transformers/model_doc/colqwen2.

## Local configuration

- Original PDFs rendered with PyMuPDF at 144 DPI, RGB.
- Official image processor, max 602,112 pixels (up to 768 merged image tokens).
- Official visual prompt, `Query: ` prefix, and default query augmentation.
- MPS BF16 inference, batch size 1, SDPA, no generation cache.
- Multiple native normalized vectors per page/query, 128 dimensions each.
- Float16 vector storage; float32 MaxSim arithmetic. Native BF16 normalization
  is approximate and is not replaced by another normalization step.

Unlike text retrieval, this index includes all 5,244 pages, including 205 pages
with empty native text. Both eligibility counts must be reported in comparisons.
The original corpus and qrels remain unchanged. Questions/answers/qrels are not
used during document encoding.

## Page encoding and resume

```bash
uv run python scripts/embed_visual_pages.py --limit 3
uv run python scripts/embed_visual_pages.py
```

The first command encodes at most three additional pages and pauses. The second
continues until all pages are complete. Model weights must already be cached;
the scripts use offline loading. PDFs are fingerprinted and page metadata is
checked against saved settings on resume. Every 10 pages, atomic progress
checkpoints advance after per-page vector files have been written.

Outputs in `data/embeddings/colqwen2/native_pages/`:

- `pages.jsonl`: the corpus ID / original PDF / zero-based page mapping.
- `pages/<corpus_id>.npy`: a variable-length token-by-128 embedding matrix.
- `pages/<corpus_id>.json`: rendered-image fingerprint, dimensions, and timing.
- `manifest.json`: model/input settings, progress, and completion state.

## Evaluation and fixed fusion

```bash
uv run python scripts/benchmark_visual.py --prepare-queries-only
uv run python scripts/benchmark_visual.py
```

If the frozen split manifest has been relocated, pass its path explicitly, for example
`--split .vscode/configs/industrial_english_split.json`. Its contents must match
the text baseline's saved split fingerprint.

The evaluator requires the complete visual page index before reporting benchmark
scores. It encodes only the 226 frozen Dev questions, storing resumable query
vectors in `data/embeddings/colqwen2/dev_queries/`. It computes exact MaxSim for
all questions against every page: sum, over query vectors, of the maximum dot
product with a page vector. Queries may be zero-padded; pages are unpadded to
avoid clipping negative maxima. Scoring is checkpointed every 100 pages.

The same page-level qrels and metric function are used for K=1,5,10,20,50.
Equal-weight RRF combines top-50 chunked BGE-M3 page rankings and top-50 visual
rankings, with smoothing constant 60, then returns 50 unique pages. This is a
fixed initial configuration, not a tuned fusion policy.

Results go to `data/results/colqwen2/dev/` and
`data/results/bge-m3-colqwen2-rrf/dev/`. Cached batched MaxSim time is an offline
evaluation measurement, not online request latency. The 57 Eval questions are
not encoded or searched.

## Initial local feasibility check (2026-12-17)

The first three pages completed on the 16 GiB M2. Each produced `(746, 128)`
vectors. Render/encode time was 17.63 seconds for the first page and 5.09 / 5.17
seconds for the next two. The small run completed in 27.9 seconds, excluding
model loading. This roughly suggests 7-8 hours for a full local page index,
before scoring, but three pages are not a reliable full-corpus runtime estimate.

That initial check indexed only three pages. The benchmark runner refuses to
label such a subset as a full-corpus result. A 100-page pilot was subsequently
selected; its scope and observations are documented below. There is no full
Dev visual or fusion score at that point. The completed comparison is recorded below.

Dev query 0 was encoded as `(32, 128)` vectors and scored against those three
pages. Independent NumPy MaxSim, official processor scoring in float32, and
batched MPS scoring matched within tolerance. The smoke-test report is stored
at `data/reports/colqwen2/smoke_test.json`. All 45 current automated tests passed.
This confirms the query/scoring path, not retrieval quality on the benchmark.

## Model size and local memory observation

The cached safetensors file is 4,418,454,832 bytes (4.42 GB / 4.115 GiB) and
contains 2,209,182,336 stored weight values (about 2.21B). The model card marks
the checkpoint Apache-2.0; its weights are downloaded locally, not accessed
through a hosted inference API.

A separate single-page BF16/MPS probe sampled allocations every 50 ms. The
largest observed MPS tensor allocation was 4.23 GiB and driver allocation was
5.14 GiB. Driver allocation includes allocator/driver overhead and overlaps with
tensor allocation; these figures must not be added. They may miss brief peaks
and are not a proven minimum system-RAM requirement. This configuration has
run successfully on the user's 16 GiB unified-memory M2. The measured report is
`data/reports/colqwen2/memory_probe.json`. At that point the full 5,244-page run was still pending.

## Fixed small-batch pilot

The user selected a small local batch before a full run. Starting from three
cached pages, encode 97 additional pages to reach the first 100 corpus IDs:

```bash
uv run python scripts/embed_visual_pages.py --limit 97
uv run python scripts/pilot_visual.py --pages 100 --queries 10
```

`--limit` counts additional pages, not the target total; check the manifest's
`completed_pages` before repeating the encoding command. The pilot script only
searches already encoded pages and never starts further document encoding.
Batch size remains 1: a 100-page dataset batch does not put 100 images into GPU
memory at once.

The pilot picks the lowest corpus IDs and lowest Dev IDs, without consulting
qrels or observed retrieval performance. The ten Dev IDs are
`0, 1, 2, 3, 5, 6, 7, 8, 9, 10`. Four of these questions have some positively
relevant pages in the first 100 pages; six have none. The latter have undefined
in-subset metrics, rather than being scored as local retrieval failures.
Global-qrels recall and the maximum possible recall from this subset are also
recorded. This pilot cannot be compared to the full-corpus Dev benchmark.

BM25 is rebuilt over native text from these same 100 candidate pages, changing
its IDF statistics. Chunked BGE-M3 uses only chunks from these pages. Text paths
exclude empty-text pages, while the visual path can search them. RRF combines
the two subset rankings. The page and question selection is fixed before any
metrics are observed; no model settings are tuned here.

Outputs in `data/results/colqwen2/pilot_100_10/` include `summary.json`,
`per_query_comparison.csv`, `rankings.jsonl`, and visual query embeddings. The
report explicitly labels its scope as a small-corpus demonstration, not a full
benchmark result. Individual rankings and gold coverage are the useful outputs;
four covered questions are too few for a reliable quality conclusion.

### Pilot observation (2026-12-17)

The next 97 pages completed in 491.25 seconds (8.19 minutes), averaging 5.06
seconds per page. Together with the original three, the first 100 pages took
about 8.65 minutes of render/encoding time, excluding model loading. They were
processed one at a time on the 16 GiB M2 without out-of-memory errors. No full
document job remained running after that pilot; its checkpoint was paused at 100/5,244 pages.

Four of the ten fixed questions have gold evidence in this restricted corpus:

| Method within the 100-page corpus | Covered questions with at least one hit in top 5 |
|---|---:|
| BM25 | 1 / 4 |
| Chunked BGE-M3 | 1 / 4 |
| ColQwen2 | 3 / 4 |
| Chunked text + ColQwen2 RRF | 2 / 4 |

For query 0, the subset contains only one of ten positive pages; ColQwen2 finds
it at rank 3, while the two text paths miss it in the top 5. For query 2, seven
of eighteen positive pages are available: ColQwen2 finds three in the top 5,
while text and fixed RRF find none. These examples show a possible visual
retrieval benefit and also that fusion does not automatically preserve every
gain. They do not establish a full-benchmark winner.

All 40 pilot rankings (four methods times ten questions), in-subset/global
metrics, and fusion rankings were checked. Visual scores were independently
checked with NumPy MaxSim. All 49 automated tests passed. The full 57-query Eval
set remains unused.

## Completed full-corpus Dev evaluation

The page index is now complete: 5,244/5,244 pages. The manifest records
32,019.74 seconds (8.89 hours) of cumulative render/encoding time across sessions,
excluding model loading. The full evaluation encoded 226 Dev questions and
computed exact MaxSim against every page. Offline batched scoring took 19.39
seconds; this excludes query encoding and is not online latency.

The five-method results and paired query comparisons are in
[retrieval-comparison.md](retrieval-comparison.md). ColQwen2 achieved Recall@10
0.5525 versus BM25's 0.5172; fixed chunked-text/visual RRF achieved 0.5699.
ColQwen2 alone had slightly higher MRR@10 and nDCG@10 than RRF, so fusion improved
average recall without improving every ranking metric.

All 1,130 saved rankings (five methods x 226 questions) were rescored against
the shared qrels. All 226 fusion rankings were independently recomputed.
Thirty query/page scores spanning the corpus matched NumPy MaxSim within
1.91e-6 absolute error. The 57 Eval questions remain unused.

```bash
uv run python scripts/benchmark_visual.py --split .vscode/configs/industrial_english_split.json
uv run python scripts/compare_retrieval.py --split .vscode/configs/industrial_english_split.json
```

The first command reuses completed query embeddings and score checkpoints.
The second validates saved rankings and regenerates the Markdown/CSV comparison
without loading either embedding model. Detailed comparison CSV files are in
`data/results/comparison/dev/`.

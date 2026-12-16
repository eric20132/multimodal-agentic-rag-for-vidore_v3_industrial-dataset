# Page-level BM25 baseline

Run one development query from the project root:

```bash
uv run python scripts/search_bm25.py
uv run python scripts/search_bm25.py --query-id 0 --top-k 10
```

The default is query ID 0 and five results. IDs outside the development split
are rejected before reading the question. This script reads question text only,
not reference answers or qrels. The final evaluation split is not searched.

## Read the code

Start with `main()`, which calls:

1. `load_dev_query`: check the frozen split and read one English question.
2. `load_pages`: read native-text JSONL records and reject duplicate page IDs.
3. `BM25Retriever`: tokenize pages, exclude tokenless pages, and build an in-memory index.
4. `search`: score the question and return pages sorted by score, then corpus ID.

`tokenize` is shared by questions and documents: Unicode NFKC normalization
(including ligatures), lowercasing, and `[a-z0-9]+` tokens. This initial version
does not use stemming, stopword removal, or repair line-break hyphenation.

The implementation uses `rank-bm25` 0.2.2 `BM25Okapi` with explicit parameters
`k1=1.5`, `b=0.75`, and `epsilon=0.25`. The package's IDF variant matters when
comparing scores with other BM25 implementations. Parameters have not been tuned.
See https://github.com/dorianbrown/rank_bm25 for the package API.

## Results and limits

Results are written to `data/results/bm25/query_<id>.json`, replacing the prior
run for that question. The file records preprocessing, parameters, input counts,
and ranked results with source metadata and a 240-character preview. The preview
is the page's opening text, not a query-centered excerpt.

Scores are ranking signals, not probabilities or relevance labels. If the query
has no index vocabulary, the result is empty. Otherwise the script returns up to
K pages, including zero or negative scores if present; equal scores are ordered
by corpus ID. Each physical page is one retrieval unit. No chunks or vectors are
created, and the index is rebuilt on every invocation.

The first local query-0 run loaded 5,244 pages and indexed 5,039. The 205 excluded
pages remain in extracted JSONL and are not removed from the benchmark qrels.
This is an end-to-end search smoke check, not a development-set evaluation or
evidence that the retrieved pages are correct. Retrieval metrics, latency, and
storage measurements are not implemented in the search script.

## Evaluate a saved development ranking

```bash
uv run python scripts/evaluate_retrieval.py
```

Defaults to the saved query-0 run and K=5. Use `--run <path>` and `--k <number>`
to select another saved development run. The run must have requested at least
K results. Evaluation reads qrels after retrieval; they never enter the index.
The script writes a sibling `query_0_metrics_at_5.json` report with per-rank
judgments and explicit metric conventions.

Hits use relevance grade > 0. Unjudged pages receive zero gain for scoring;
this does not establish that they are semantically irrelevant. Precision divides
hits by K, Recall divides by all positive qrels (including unindexable pages),
and reciprocal rank is 1 / the first positive rank within K, or 0 if none.
For a single query this is RR@K; MRR@K requires averaging over queries.
nDCG uses linear gains equal to relevance grade and log2(rank + 1) discount.
This convention is explicit and is not claimed to reproduce the official
ViDoRe evaluator. All retrieval methods must share the same metric conventions.

The snapshot card defines grade 1 as evidence needed for the answer, possibly
incomplete, and grade 2 as containing the complete answer. The first query-0
ranking is a baseline observation, not a tuning target or full-set result.

## Full development baseline

```bash
uv run python scripts/benchmark_bm25.py
```

This builds the same index once and searches each of the 226 frozen development
queries once, retrieving 50 pages per query. It reads only development questions
and qrels. Each ranking prefix is scored at K=1,5,10,20,50 with the same metric
function as the single-query evaluator. All questions, including zero-hit ones,
receive equal weight in macro averages. No parameters are tuned in this run.

Outputs under `data/results/bm25/dev/` (replaced on rerun):

- `summary.json`: average metrics, parameters, split hash, environment, and timing.
- `per_query_metrics.csv`: one row per query and cutoff, including search time.
- `rankings.jsonl`: all 226 questions and ranked results with source metadata.

The timing covers a single sequential pass without warmup. Search time includes
tokenization, scoring, sorting, and result snippets; it excludes file reads,
index building, qrels scoring, and output writing. A question's search time is
for top-50 retrieval, not a separate measurement for each cutoff. The index is
in memory; generated run-file sizes are not index storage measurements.

### Initial local results (2026-12-15)

Native text, 5,244 input pages, 5,039 indexed pages; rank-bm25 0.2.2; the same
tokenizer and parameters as the single-query baseline. nDCG uses linear gains.
These are project development results, not official benchmark scores.

| K | Precision | Recall | MRR@K | nDCG@K | Queries with no hits |
|---|---:|---:|---:|---:|---:|
| 1 | 0.4513 | 0.2566 | 0.4513 | 0.4270 | 124 |
| 5 | 0.2150 | 0.4381 | 0.5432 | 0.4534 | 69 |
| 10 | 0.1429 | 0.5172 | 0.5532 | 0.4739 | 52 |
| 20 | 0.0883 | 0.5792 | 0.5562 | 0.4946 | 42 |
| 50 | 0.0458 | 0.6624 | 0.5586 | 0.5210 | 24 |

Measured search latency: P50 22.02 ms, P95 61.66 ms. Timing varies by machine
and run. Query 0's top-five results match the earlier single-query run. The
57 final evaluation queries remain unused. Future retrieval methods should use
the same query split and metric conventions for comparison.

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

# Full-corpus development retrieval comparison

All 226 frozen English Dev questions search the full 27-PDF / 5,244-page collection.
Text methods index 5,039 nonempty native-text pages; visual retrieval indexes all 5,244.
The 57 held-out Eval questions remain unused. These are development results, not a final test score.
Split SHA256: `a78cf19479d911e6c962e4b71de47e62d4fad6e87db021a730128e75616e38df`.

| Method | Recall@5 | Recall@10 | Recall@20 | Recall@50 | MRR@10 | nDCG@10 | No hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.4381 | 0.5172 | 0.5792 | 0.6624 | 0.5532 | 0.4739 | 52 / 226 |
| BGE-M3 whole page | 0.3948 | 0.4736 | 0.5559 | 0.6729 | 0.4951 | 0.4111 | 57 / 226 |
| BGE-M3 chunks (512/64) | 0.3992 | 0.4989 | 0.5833 | 0.6878 | 0.5343 | 0.4423 | 52 / 226 |
| ColQwen2 | 0.4715 | 0.5525 | 0.6386 | 0.7423 | 0.6297 | 0.5273 | 38 / 226 |
| BGE-M3 chunks + ColQwen2 RRF | 0.4804 | 0.5699 | 0.6593 | 0.7495 | 0.6206 | 0.5239 | 33 / 226 |

## Paired query comparisons

Each question has equal weight. Wins/ties/losses compare Recall@10, not statistical significance.

| Method A vs B | Mean recall delta (percentage points) | A wins | Ties | A loses |
|---|---:|---:|---:|---:|
| ColQwen2 vs BM25 | +3.53 | 62 | 128 | 36 |
| ColQwen2 vs BGE-M3 chunks (512/64) | +5.36 | 65 | 129 | 32 |
| BGE-M3 chunks + ColQwen2 RRF vs ColQwen2 | +1.74 | 39 | 154 | 33 |

## Evaluation conventions and limits

- Page-level relevance: grade > 0 is a hit; all Dev questions are included.
- nDCG uses linear relevance gains, log2(rank + 1) discount, and zero gain for unjudged pages.
- Recall is the fraction of all relevant pages retrieved per question, averaged across questions.
- RRF combines the top 50 chunked BGE-M3 pages and top 50 ColQwen2 pages, with equal weights and constant 60. This fixed setting is not tuned here.
- All saved rankings and query metrics were recomputed against qrels and checked against their summaries.
- Visual MaxSim scoring is batched offline. Its timing and cached ranking lookup are not comparable to end-to-end online latency.
- The comparison measures retrieval only, not LLM answer quality or hallucination rates.

## Reproduce

```bash
uv run python scripts/benchmark_visual.py --split .vscode/configs/industrial_english_split.json
uv run python scripts/compare_retrieval.py --split .vscode/configs/industrial_english_split.json
```

Detailed results: `data/results/comparison/dev/summary.csv` and `per_query_metrics.csv`.
Each method also retains its own `summary.json`, `rankings.jsonl`, and per-query metrics under `data/results/<method>/dev/`.

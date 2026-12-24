# Historical development retrieval comparison

> Development-stage snapshot. The original 57-question holdout was subsequently evaluated with a frozen method. See [the final 283-question results](official-benchmark-results.md). The statement below about unused Eval questions describes this earlier stage.

All 226 frozen English Dev questions search the full 27-PDF / 5,244-page collection.
Text methods index 5,039 nonempty pages (native text or official Markdown); visual retrieval indexes all 5,244.
The 57 held-out Eval questions remain unused. These are development results, not a final test score.
Split SHA256: `a78cf19479d911e6c962e4b71de47e62d4fad6e87db021a730128e75616e38df`.

| Method | Recall@5 | Recall@10 | Recall@20 | Recall@50 | MRR@10 | nDCG@10 | No hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.4381 | 0.5172 | 0.5792 | 0.6624 | 0.5532 | 0.4739 | 52 / 226 |
| BGE-M3 whole page | 0.3948 | 0.4736 | 0.5559 | 0.6729 | 0.4951 | 0.4111 | 57 / 226 |
| BGE-M3 chunks (512/64) | 0.3992 | 0.4989 | 0.5833 | 0.6878 | 0.5343 | 0.4423 | 52 / 226 |
| ColQwen2 | 0.4715 | 0.5525 | 0.6386 | 0.7423 | 0.6297 | 0.5273 | 38 / 226 |
| BGE-M3 chunks + ColQwen2 RRF | 0.4804 | 0.5699 | 0.6593 | 0.7495 | 0.6206 | 0.5239 | 33 / 226 |
| EVIE-4.5B | 0.5573 | 0.6438 | 0.7317 | 0.8230 | 0.7332 | 0.6297 | 23 / 226 |
| BGE-M3 chunks + EVIE RRF | 0.5112 | 0.5910 | 0.6746 | 0.8017 | 0.6355 | 0.5474 | 27 / 226 |
| BGE-M3 official Markdown | 0.3691 | 0.4633 | 0.5326 | 0.6663 | 0.4863 | 0.4021 | 57 / 226 |
| EVIE + Qwen3-VL-Reranker-2B (top 20) | 0.5397 | 0.6410 | 0.7317 | 0.8230 | 0.7210 | 0.6188 | 23 / 226 |
| EVIE + Qwen3-VL-Reranker-8B (top 20) | 0.5704 | 0.6476 | 0.7317 | 0.8230 | 0.7662 | 0.6547 | 23 / 226 |

## Paired query comparisons

Each question has equal weight. Wins/ties/losses compare Recall@10, not statistical significance.

| Method A vs B | Mean recall delta (percentage points) | A wins | Ties | A loses |
|---|---:|---:|---:|---:|
| ColQwen2 vs BM25 | +3.53 | 62 | 128 | 36 |
| ColQwen2 vs BGE-M3 chunks (512/64) | +5.36 | 65 | 129 | 32 |
| BGE-M3 chunks + ColQwen2 RRF vs ColQwen2 | +1.74 | 39 | 154 | 33 |
| EVIE-4.5B vs ColQwen2 | +9.12 | 70 | 138 | 18 |
| BGE-M3 chunks + EVIE RRF vs EVIE-4.5B | -5.28 | 23 | 145 | 58 |
| BGE-M3 chunks + EVIE RRF vs BGE-M3 chunks + ColQwen2 RRF | +2.11 | 32 | 177 | 17 |
| EVIE + Qwen3-VL-Reranker-2B (top 20) vs EVIE-4.5B | -0.28 | 24 | 176 | 26 |
| EVIE + Qwen3-VL-Reranker-8B (top 20) vs EVIE-4.5B | +0.38 | 27 | 180 | 19 |
| EVIE + Qwen3-VL-Reranker-8B (top 20) vs EVIE + Qwen3-VL-Reranker-2B (top 20) | +0.66 | 30 | 181 | 15 |

## EVIE development findings

EVIE Recall@10 changes from ColQwen2's 0.5525 to 0.6438 (+9.12 percentage points). nDCG@10 changes from 0.5273 to 0.6297.

The unchanged equal-weight BGE-M3/EVIE fusion scores Recall@10 0.5910 and nDCG@10 0.5474. Fusion settings were fixed before this evaluation; no weights or candidate depths were tuned. Use the measured single-model EVIE result as the reference for further hybrid experiments.


## Visual reranker findings

Both rerankers use the same 226 Dev questions and EVIE top-20 candidates, with BF16, SDPA, the same instruction and image limits. Ranks 21–50 are preserved.

| Comparison | nDCG@10 delta | nDCG wins | Ties | Losses |
|---|---:|---:|---:|---:|
| EVIE + Qwen3-VL-Reranker-2B (top 20) vs EVIE-4.5B | -0.010846 | 61 | 88 | 77 |
| EVIE + Qwen3-VL-Reranker-8B (top 20) vs EVIE-4.5B | +0.024988 | 77 | 95 | 54 |
| EVIE + Qwen3-VL-Reranker-8B (top 20) vs EVIE + Qwen3-VL-Reranker-2B (top 20) | +0.035833 | 85 | 98 | 43 |

| Reranker | Pair scoring total (seconds) | Mean pair (seconds) | Peak allocated GPU GiB |
|---|---:|---:|---:|
| EVIE + Qwen3-VL-Reranker-2B (top 20) | 654.10 | 0.145 | 4.23 |
| EVIE + Qwen3-VL-Reranker-8B (top 20) | 1098.88 | 0.243 | 15.49 |

Timing covers pair preprocessing and inference, including cold first pairs. It excludes model download/loading, rendering, scheduling and transfers; it is not end-to-end query latency or invoiced compute time.

Reranking can improve order within the candidate head. Recall@20 and Recall@50 remain unchanged because their candidate sets are unchanged. The same no-hit count at K=10 does not imply that the individual missed questions are identical.


## Evaluation conventions and limits

- Page-level relevance: grade > 0 is a hit; all Dev questions are included.
- nDCG uses linear relevance gains, log2(rank + 1) discount, and zero gain for unjudged pages.
- Recall is the fraction of all relevant pages retrieved per question, averaged across questions.
- RRF combines the top 50 chunked BGE-M3 pages and top 50 visual pages (ColQwen2 or EVIE), with equal weights and constant 60. This fixed setting is not tuned here.
- All saved rankings and query metrics were recomputed against qrels and checked against their summaries.
- Visual MaxSim scoring is batched offline. Its timing and cached ranking lookup are not comparable to end-to-end online latency.
- The comparison measures retrieval only, not LLM answer quality or hallucination rates.

## Reproduce

```bash
uv run python scripts/benchmark_visual.py --split configs/industrial_english_split.json
uv run modal run scripts/modal_evie_pilot.py --dev-queries
uv run python scripts/benchmark_evie.py
uv run modal run scripts/modal_rerank_pilot.py --all-dev
uv run modal run scripts/modal_rerank_pilot.py --model-size 8b --all-dev
uv run python scripts/compare_retrieval.py --split configs/industrial_english_split.json --include-rerankers
```

Detailed results: `data/results/comparison/dev/summary.csv` and `per_query_metrics.csv`.
Each method also retains its own `summary.json`, `rankings.jsonl`, and per-query metrics under `data/results/<method>/dev/`.

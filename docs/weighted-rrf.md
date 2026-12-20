# Weighted BGE-M3 / EVIE rank fusion

All 226 frozen English Dev queries use the existing top-50 BGE-M3 chunk rankings and top-50 EVIE rankings from full-corpus retrieval. No embeddings are regenerated, and no GPU, Modal, or external model API calls are made. The 57 Eval queries remain unused.

EVIE weight is fixed at 1. Text weights are 0, 0.1, 0.25, 0.5, 1; RRF constant is 60.

`score(page) = text_weight / (60 + text_rank) + 1 / (60 + EVIE_rank)`

An absent page contributes zero for that branch. A zero-weight branch adds no candidates. Ties use ascending corpus ID. Page-level metrics use the existing linear-gain nDCG definitions.

| Text weight | Recall@5 | Recall@10 | Recall@20 | Recall@50 | MRR@10 | nDCG@10 | No hits@10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.5573 | 0.6438 | 0.7317 | 0.8230 | 0.7332 | 0.6297 | 23 / 226 |
| 0.1 | 0.5562 | 0.6389 | 0.7282 | 0.8230 | 0.7199 | 0.6191 | 23 / 226 |
| 0.25 | 0.5421 | 0.6246 | 0.7268 | 0.8230 | 0.6971 | 0.6002 | 23 / 226 |
| 0.5 | 0.5319 | 0.6050 | 0.7008 | 0.8230 | 0.6650 | 0.5688 | 25 / 226 |
| 1 | 0.5112 | 0.5910 | 0.6746 | 0.8017 | 0.6355 | 0.5474 | 27 / 226 |

Best Dev nDCG@10 in this fixed grid: text weight **0**, EVIE weight **1**. This is a development selection result, not a held-out test result. Exact ties select the smaller text weight.

For text weights up to 0.5, a text-only page scores at most `0.5/61`, below even EVIE rank 50's `1/110`. These settings therefore reorder the existing EVIE top 50 rather than adding new text-only candidates to that top 50. This explains their unchanged Recall@50; changes at smaller K measure ranking effects.

## Query-level differences from EVIE alone

| Text weight | Metric@10 | Mean delta | Wins | Ties | Losses |
|---:|---|---:|---:|---:|---:|
| 0 | recall | +0.000000 | 0 | 226 | 0 |
| 0 | ndcg | +0.000000 | 0 | 226 | 0 |
| 0 | reciprocal_rank | +0.000000 | 0 | 226 | 0 |
| 0.1 | recall | -0.004832 | 12 | 192 | 22 |
| 0.1 | ndcg | -0.010606 | 44 | 130 | 52 |
| 0.1 | reciprocal_rank | -0.013336 | 18 | 187 | 21 |
| 0.25 | recall | -0.019193 | 16 | 172 | 38 |
| 0.25 | ndcg | -0.029535 | 42 | 113 | 71 |
| 0.25 | reciprocal_rank | -0.036160 | 21 | 175 | 30 |
| 0.5 | recall | -0.038773 | 20 | 158 | 48 |
| 0.5 | ndcg | -0.060869 | 43 | 87 | 96 |
| 0.5 | reciprocal_rank | -0.068266 | 24 | 152 | 50 |
| 1 | recall | -0.052761 | 23 | 145 | 58 |
| 1 | ndcg | -0.082297 | 41 | 80 | 105 |
| 1 | reciprocal_rank | -0.097752 | 21 | 145 | 60 |

## Validation and limits

- Source summaries were independently recomputed from the saved rankings and Dev qrels.
- Weight 0 reproduces every EVIE top-50 ranking and all shared metrics exactly.
- Weight 1 reproduces every existing equal-weight RRF top-50 ranking and all shared metrics exactly.
- These comparisons describe means and paired counts; they do not establish statistical significance.
- Candidate depth and RRF constant are fixed. This experiment covers only the listed weights and saved candidates.
- Existing baseline outputs are preserved; source hashes and every weighted ranking are saved separately.

## Reproduce

```bash
uv run python scripts/benchmark_weighted_rrf.py
```

Artifacts: `data/results/bge-m3-evie-weighted-rrf/dev/`. Each `text_*` directory contains its rankings and query metrics; aggregate CSVs and `summary.json` record the complete grid.

# Final Industrial English Retrieval Results

Evaluation covers all 5,244 document pages and 283 English questions. For each
question, Qwen3-VL-Reranker-8B reranks EVIE's first 20 pages; ranks 21–50 remain
unchanged. All 5,660 query–page scores are complete, including 4,520 reused,
validated development scores.

Metrics are computed using a pinned version of the official ViDoRe evaluator.
This is offline ranking evaluation, excluding answer generation, latency
measurement and leaderboard submission.

## All 283 Questions

| Metric | EVIE | EVIE + Qwen3-VL-Reranker-8B |
| --- | ---: | ---: |
| nDCG@5 | 0.6006 | 0.6265 |
| nDCG@10 | 0.6130 | 0.6346 |
| Recall@5 | 0.5405 | 0.5501 |
| Recall@10 | 0.6259 | 0.6330 |
| Recall@20 | 0.7209 | 0.7209 |
| Recall@50 | 0.8199 | 0.8199 |
| Precision@10 | 0.2053 | 0.2099 |
| MRR (returned top 50) | 0.7229 | 0.7544 |

Reranking changes only the order of the first 20 pages, so Recall@20 and
Recall@50 remain unchanged. MRR uses the official `recip_rank` over the supplied
top 50, rather than the MRR@10 used in earlier reports.

## nDCG@10 by Query Group

| Query group | EVIE | EVIE + 8B |
| --- | ---: | ---: |
| Development: 226 questions | 0.6297 | 0.6547 |
| Former heldout evaluation: 57 questions | 0.5467 | 0.5548 |

The earlier 0.6547 result covers the 226 development questions; the full-English
result is 0.6346. The former 57 heldout questions also improve, but score lower
than the development group. Statistical significance has not been tested. These
57 questions have now been evaluated; tuning based on these results means they
can no longer serve as an unseen final test set.

## Comparison with Selected Published Experiments

| Method | Industrial English nDCG@10 |
| --- | ---: |
| Published EVIE | 0.6132 |
| This project's EVIE | 0.6130 |
| This project's EVIE + Qwen3-VL-Reranker-8B | 0.6346 |
| Published EVIE + JEV-27B-VL | 0.6357 |
| Published VisAgentRet | 0.6395 |

This project's result is approximately 0.0011 below the published JEV result and
0.0049 below VisAgentRet; it does not exceed either method. The evaluated language
scope and official scoring method are aligned, but model revisions, image
processing and retrieval settings may still differ. This comparison makes no
claim about current overall leaderboard placement or statistical significance.

Published experiment source:
[Pure Vision ViDoRe v3](https://huggingface.co/blog/Ryenhails/pure-vision-vidore-v3).

## Reproducibility Artifacts

- Full published metrics: [official_results.json](../reports/official/official_results.json).
- Aggregate metrics: [comparison.csv](../reports/official/comparison.csv).
- Frozen evaluation settings: [frozen_protocol.json](../reports/official/frozen_protocol.json).
- Official evaluator commit: `a70f23af8bb3b33efe8a4a6c6c15a6e2d978035e`.
- Recompute metrics on a new checkout using the [CPU replay instructions](reproduce.md), without Modal GPU calls.

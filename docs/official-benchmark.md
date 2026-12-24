# Frozen full-English Industrial benchmark

The selected method is EVIE-4.5B + Qwen3-VL-Reranker-8B, using the existing
EVIE top 50 and reranking only the first 20. This experiment extends evaluation
from 226 English Dev questions to all **283 English questions** over the same
5,244 pages. It does not mix translations or claim an average over other domains.

The method is frozen in
`data/results/official-industrial-english/frozen_protocol.json` before reading
the former 57 heldout relevance judgments. The protocol records query hashes,
the original split, dataset revision, index hash, selected model revisions,
inference settings, Dev selection artifacts and official evaluator version.
Sources/settings that differ from that snapshot fail explicitly. After this
experiment, the former 57 questions are consumed; further tuning is exploratory.

## Execute

Run in order from the project root:

```bash
# 1. Modal: copy validated Dev query vectors and encode only missing 57 questions.
uv run modal run scripts/modal_evie_pilot.py --official-english-queries

# 2. Mac: exact full-corpus MaxSim for the missing 57; merge existing Dev rankings.
uv run python scripts/official_benchmark.py search --device mps

# 3. Modal: import validated 226-query 8B scores; rerank the remaining 57 × 20 pairs.
uv run modal run scripts/modal_rerank_pilot.py --model-size 8b --official-english

# 4. CPU: replay the complete rankings through the pinned official evaluator.
uv run python scripts/official_benchmark.py evaluate
```

The first Modal command makes no calls if all 283 vectors are already valid.
Search resumes the 57-row score matrix and preserves Dev scores/rankings.
The reranker resumes each pair and validates imported Dev question, page,
PDF/PNG, model and ranking identity before reuse. The complete run contains
5,660 pairs, of which 4,520 are reused and 1,140 are new. Model workers retain
their weights across question batches and end with each Modal App.

## Evaluator and environment

The official upstream evaluator is pinned to
`a70f23af8bb3b33efe8a4a6c6c15a6e2d978035e`, the same source version reported
by the reference JEV and VisAgentRet pipelines. Upstream `evaluator.py` and
`base_pipeline.py` are downloaded and SHA256-verified without edits. Namespace
loading avoids importing the repository's unrelated model implementations.
The actual upstream `evaluate_retrieval` and `aggregate_results` functions run
with `pytrec_eval.RelevanceEvaluator` in an isolated CPU environment.

This environment and source download have been prepared locally. To reproduce
on another checkout:

```bash
uv venv .venv-official-eval --python .venv/bin/python
uv pip install --python .venv-official-eval/bin/python -r requirements-official-eval.txt
uv run python scripts/official_vidore_eval.py bootstrap
```

This is **official evaluator ranking replay**, with timing disabled, not an
end-to-end official CLI indexing/search timing or a leaderboard submission.
Final ranks are encoded as unique decreasing scores because reranker margins
and the untouched EVIE tail have incomparable numeric scales. This preserves
the model-generated order; it does not use qrels to reorder results.

The local pinned-Parquet loader mirrors the upstream English filter, string ID
conversion and integer relevance mapping. Dummy image slots are supplied only
to the replay adapter's no-op indexing step; actual model predictions were
computed from original PDF page images. No images are needed to score saved
rankings. Qrels are used only for metrics, never as model inputs.

## Metric audit and outputs

Before consuming heldout labels, the actual upstream evaluator was run on the
existing Dev rankings:

| Method | Existing linear-gain nDCG@10 | Official evaluator nDCG@10 |
|---|---:|---:|
| EVIE | 0.6296892133858903 | 0.6296892133858903 |
| EVIE + 8B | 0.6546770051996643 | 0.6546770051996644 |

Thus the existing nDCG@10 formula agrees with this official evaluator to
floating-point precision. A two-query integration test also checks graded
linear gains and the inclusion of a query with no retrieved relevant page.

Public metrics, rankings and provenance are included under
[`reports/official/`](../reports/official/). Run the lightweight replay described
in [reproduce.md](reproduce.md) to recompute them on a new checkout.

Full local inference results are written under `data/results/official-industrial-english/`:

- `frozen_protocol.json`: frozen method and source provenance.
- `dev_metric_audit/`: actual 226-query upstream metric audit.
- `remaining_57_maxsim/`: resumable exact search scores for former heldout queries.
- `official_payload.json`: exact IDs, qrels and ranked runs passed for scoring.
- `official_results.json`: upstream per-query, full-283, Dev-226 and former-heldout-57 metrics.
- `comparison.csv`: complete aggregate metrics for EVIE and EVIE + 8B.
- `published_comparison.json`: numerical differences from selected published Industrial runs.

New inference artifacts are separate from the Dev artifacts:
`data/embeddings/evie-4.5b/modal_l40s_fp16/official_english_queries/`,
`data/results/evie-4.5b/official_english/`, and
`data/results/evie-qwen3-vl-reranker-8b/official_english/`.

Metrics include `ndcg_cut_5/10`, `recall_5/10/20/50`, `P_10`, and `recip_rank`.
Here `recip_rank` uses the returned top 50, so it is not labelled MRR@10.
Report the full 283-query score for external benchmark comparisons and the
former-heldout-57 group as a separate fixed-method generalization check.

## Interpretation and latency

Selected reference Industrial English nDCG@10 scores are EVIE 0.6132,
EVIE + JEV-27B-VL 0.6357 and VisAgentRet 0.6395. A numerical improvement over
these reported runs is not automatically a current overall leaderboard record
or statistical-significance claim. Dataset/model revisions and image settings
must be disclosed; other benchmark domains remain unevaluated in this project.

The reference authors report speed as well as accuracy: one-query timings are
1.47 s for their reranker and 49.3 s for their agent on the sampled HR queries,
using different GPUs. Concurrent-run throughput numbers differ from individual
query wait time. This phase prioritizes retrieval quality, retaining our timing
logs without claiming low-latency production readiness.

Sources:
[official evaluator](https://github.com/illuin-tech/vidore-benchmark/blob/a70f23af8bb3b33efe8a4a6c6c15a6e2d978035e/src/vidore_benchmark/pipeline_evaluation/evaluator.py),
[published pipelines](https://huggingface.co/blog/Ryenhails/pure-vision-vidore-v3),
[JEV reproducibility details](https://github.com/Ryenhails/Jev-reranker).

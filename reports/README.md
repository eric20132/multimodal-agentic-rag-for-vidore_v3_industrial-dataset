# Published artifacts

These files let readers inspect results without downloading document pages or
model weights. They contain identifiers, numeric metrics and method provenance,
not queries, reference answers or page content.

- `official/comparison.csv`: full-283-query aggregate results.
- `official/official_results.json`: official evaluator aggregates and per-query
  metrics, including original Dev and former-heldout subsets.
- `official/frozen_protocol.json`: original pre-extension protocol and hashes.
- `official/rankings/*.jsonl`: top-50 corpus IDs in predicted order for each
  English question. Reranker scores and EVIE scores have different scales;
  replay uses monotonically decreasing synthetic scores to preserve order.
- `official/corpus_ids.json`: the 5,244 corpus IDs in the search scope.
- `dev/comparison.csv`: historical 226-query experiments. These are not the
  full-English final results; MRR cutoffs also differ from the official replay.
- `latency/single_l40s_query_0.json`: three warm, recomputed trials of one
  development query, excluding initialization and answer generation.
- `replay_settings.json`: dataset metadata checksums, query groups and run paths.
- `manifest.json`: SHA-256 checksums of the machine-readable release artifacts.

Run `python3 scripts/replay_published_results.py --check` to verify integrity.
For actual metric recomputation, follow [reproduction](../docs/reproduce.md).
Metadata is fetched from its original pinned dataset source rather than copied
into this repository. No model inference occurs during ranking replay.

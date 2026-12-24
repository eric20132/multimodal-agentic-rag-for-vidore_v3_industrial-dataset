# Reproducing v0.1

Run commands from the repository root using Python 3.12+ and uv.
`uv sync --frozen` installs the locked local environment. Modal GPU images pin
their own dependencies in the worker scripts; those are separate environments.

## Saved-ranking replay (recommended first)

Follow the CPU replay commands in [README](../README.md#try-it-without-a-gpu).
`--check` requires only Python's standard library and verifies checksums and ID
coverage. Full replay additionally downloads pinned query/qrels metadata and
upstream evaluator source. It recomputes both methods' per-query metrics without
models, PDFs, a Modal account or API keys. Output goes to the ignored
`data/results/public-replay/official_results.json`.

## Regenerating model predictions

These commands perform real model inference and can take substantial time and
storage. Local paths under `data/` are derived artifacts, not distributed inputs.
The original frozen run also depends on hashes of its intermediate artifacts;
recreating predictions is distinct from verifying the published ranks.

1. Download the complete dataset with
   `uv run python scripts/download_dataset.py`.
2. Extract native text with
   `uv run python scripts/extract_pdf_text.py --all`.
   Follow [text extraction](native-text-extraction.md) and
   [BM25](bm25-baseline.md) for validation and development evaluation.
3. For BGE-M3 page/chunk embeddings, see
   [text embedding baseline](text-embedding-baseline.md).
   For ColQwen2, see [visual retrieval](visual-retrieval.md).
4. Configure your own Modal credentials using `uv run modal setup`.
   Run a small EVIE pilot first:
   `uv run modal run scripts/modal_evie_pilot.py --pages 3`.
   Full page indexing uses `--all`. Query encoding, local exact search and
   development evaluation are documented in [Modal EVIE](modal-evie-pilot.md).
5. Run [visual reranking](visual-reranking.md), including the selected 8B model.
   [Official full-English evaluation](official-benchmark.md) extends the
   existing development artifacts to the remaining 57 questions.

The official extension workflow validates and reuses development results; it is
not a replacement for the earlier indexing/search/reranking steps. Do not expect
its commands alone to regenerate an empty checkout. Saved-ranking replay above
is the supported lightweight way to reproduce published metric values.

## Resource lifecycle

Modal commands allocate remote CPU/GPU resources and may consume credits.
Workers end with the run's App; persistent model/index Volumes remain for reuse
and may incur storage charges. Reuse checkpoints rather than deleting outputs
and restarting. No benchmark or test command should require committing tokens.

For latency, [query-latency.md](query-latency.md) explains the resident-worker
experiment, warm-up, exact scoring precision and excluded startup work. A warm
single-query measurement is not a serving capacity test.

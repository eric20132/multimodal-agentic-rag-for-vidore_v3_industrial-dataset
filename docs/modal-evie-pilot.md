# EVIE-4.5B FP16 pilot on Modal L40S

This is a bounded feasibility and throughput pilot, not a full-corpus benchmark.
The current GPU is configured centrally by `GPU_TYPE` and `GPU_USD_PER_SECOND` in
`scripts/evie_pilot.py`; allocation, validation, output paths, and cost projections
use those same values. The L40S selection replaces L4 after capacity delays.
The existing model-cache Volume is shared across GPU types.
It runs `tencent/EVIE-4.5B` on one NVIDIA L40S with FP16 weights, batch size 1,
SDPA, bidirectional full attention, and the full 2,048-dimensional projection.
HAC token compression and Prefix-MRL dimension reduction are disabled. Individual
internal recurrent states may use float32, as defined by the upstream model;
actual parameter dtypes are recorded. Non-finite FP16 outputs fail rather than
silently switching to another precision.

## Run

Modal setup must already be complete. GPU use also requires an eligible account
and a valid payment method. No Voyage key or `.env` file is used.

Optional local-only preparation, with no cloud or model downloads:

```bash
uv run python scripts/evie_pilot.py --pages 3
```

Start the actual cloud pilot:

```bash
uv run modal run scripts/modal_evie_pilot.py --pages 3
```

The local entrypoint performs the same preparation automatically, so the first
command is optional. The Modal command starts cloud work and consumes compute
credits. The first run also builds the pinned Linux image and downloads about
9 GB of model weights on a CPU worker. Neither weights nor CUDA dependencies
are installed on the Mac. Subsequent runs reuse the model Volume.

After the three-page run succeeds, measure a larger restricted corpus:

```bash
uv run modal run scripts/modal_evie_pilot.py --pages 100
```

These are two separate pilots, not an additional-100-pages option. Completed
local pilot results are validated and reused without another inference call.
An interrupted pilot can be rerun, but it may re-encode all its selected pages.

## Full-corpus encoding

After validating the pilots, run:

```bash
uv run modal run scripts/modal_evie_pilot.py --all
```

This encodes all 5,244 original PDF pages, including pages with empty native text.
It uses the same pinned EVIE weights, FP16, rendering, and processor settings.
The full index is separate from pilot artifacts; pilot vectors are not imported.
No queries or relevance judgments are used in this encoding mode.

The Mac fingerprints the PDF contents and page mapping, then renders at most
100 pages per batch. A single background rendering worker prepares one batch
ahead while the current batch is encoded, transferred, and checkpointed. It
does not render the entire corpus into memory or run multiple PDF renders
concurrently. Rendering failures propagate after the current batch is saved;
the lookahead worker is joined when the run exits.
Each batch invokes the same `EvieEncoder.encode` method
sequentially. A Modal class lifecycle hook loads the model once per container,
and the first batch warms it up. Later batches reuse the resident model and
processor, printing `model_reused=True`. The class is limited to one container
and keeps it warm for up to 300 seconds between calls. A container replacement
or a longer idle gap can still require a new load; checkpoints remain usable.
The running container is billable while waiting for the next local batch.
The existing model Volume is shared, and CPU cache preparation is invoked once
per incomplete full run. Startup and transfer still add to pure encoding time.
The `modal run` App stops when its local entrypoint finishes, releasing its
compute containers; the named model-cache Volume persists independently.

Outputs are written to:

```text
data/embeddings/evie-4.5b/modal_l40s_fp16/full_pages/
  inputs.json          # Immutable model settings, PDF hashes, page mappings
  pages/<corpus_id>.npy
  checkpoints/<corpus_id>.json
  batches/through_<completed_count>.json
  model_cache.json
  pages.jsonl          # Final page-to-vector index, written on completion
  manifest.json        # Progress and complete/in_progress status
```

Every returned page is validated and saved atomically before its checkpoint is
committed. Rerun the same `--all` command after interruption: matching checkpoints,
vector hashes, shapes, and normalization are verified before completed pages are
skipped. Files without committed checkpoints are re-encoded. A local writer lock
prevents concurrent runs from overwriting the index. Changed inputs and corrupt
committed artifacts fail explicitly. A fully completed run validates locally and
does not invoke either remote function again.

Full-corpus encoding does not generate query embeddings or compute retrieval
metrics. Once complete, encode only the frozen 226 English Dev questions:

```bash
uv run modal run scripts/modal_evie_pilot.py --dev-queries
```

This reuses the pinned EVIE model and official `process_queries` defaults on
Modal, saving each query atomically with a checksum under the sibling
`dev_queries/` directory. Interrupted query runs resume; completed caches are
validated and reused without remote compute. The 57 Eval questions are excluded.

Run exact full-corpus MaxSim and the fixed fusion comparison locally:

```bash
uv run python scripts/benchmark_evie.py
uv run python scripts/compare_retrieval.py --split .vscode/configs/industrial_english_split.json --include-evie
```

`benchmark_evie.py` uses float32 dot products and exact MaxSim, padding query
vectors only. Each page file is checked against its saved hash, shape, and
normalization before scoring. Scoring checkpoints every 100 pages. Rankings
use corpus ID to break ties. Fusion uses the same top-50 candidates, equal
weights, and RRF constant 60 as the existing ColQwen2 comparison.

Results are saved under `data/results/evie-4.5b/dev/` and
`data/results/bge-m3-evie-rrf/dev/`. Shared scoring computes macro Recall,
precision, MRR, and linear-gain nDCG at K = 1, 5, 10, 20, 50. Offline batched
scoring time is not an end-to-end online latency measurement. The comparison
script independently recomputes all query metrics from saved rankings and qrels.

## What is sent and where it runs

1. The Mac reads page identities and PDF filenames, verifies query 0 is Dev,
   and renders selected original PDF pages at 144 DPI in RGB.
2. Only PNG bytes, corpus IDs, the English query, and a provenance fingerprint
   are passed to the cloud. No native text, Markdown, reference answer, qrels,
   `.env`, or project directory is uploaded to the image or model cache.
3. A CPU worker caches pinned public model files in the Modal v2 Volume
   `multimodal-rag-evie-model-cache`. GPU time is not used for that download.
4. One L40S worker loads the weights, warms up on one page, encodes each selected
   page and query with the official processor, and streams FP16 NumPy artifacts
   back to the Mac. The processor cap is 1,024 visual tokens (1,048,576 pixels),
   so it resizes the original rendered images. Model-specific preprocessing is
   recorded and differs from the existing ColQwen2 baseline.
5. The Mac validates dimensions, finite values, norms, and full result coverage.
   Independent NumPy FP32 MaxSim is checked against official processor scores.
   Only then are qrels read locally to annotate the restricted ranking.

The cloud worker is single-use with one container maximum and no automatic job
retries. It has a 30-minute function timeout; this is a bound on function runtime,
not a hard monetary limit. Persistent Volume storage remains billable after
compute stops. Billing/remaining credits in Modal's dashboard are authoritative.

## Selection and interpretation

- **3 pages:** corpus IDs `[0, 1, 166]`, with English Dev query 0. Page 166 is an
  already inspected relevant example. This is deliberately a positive control
  with distractors, not an unbiased retrieval-quality evaluation.
- **100 pages:** the first 100 corpus IDs and query 0, chosen before scoring.
  A relevant page outside those candidates cannot be retrieved. The report
  records gold coverage and the maximum possible full-corpus recall, rather
  than presenting subset retrieval as a full benchmark.

The 100-page sample also does not represent the length/layout mix of all 27 PDFs.
Its time projection is preliminary. Neither pilot can establish that EVIE beats
ColQwen2 or RRF; that requires all 5,244 pages and the same 226 Dev questions.
The 57 held-out Eval questions remain unused.

## Output

```text
data/results/evie-4.5b/modal_l40s_fp16/pilot_3_query_0/
  inputs.json          # Model/source revisions, query and page provenance
  images/<id>.png      # Actual locally rendered page images
  pages/<id>.npy       # Variable token count x 2048, float16
  query_0.npy          # Query token vectors, float16
  rankings.json        # Scores, page identities, locally added relevance grades
  summary.json         # Written only after the full result stream validates
```

The 100-page run uses `pilot_100_query_0/`. Partial vector files can remain after
a failure; a missing completed `summary.json` means the pilot is incomplete.

The summary records model loading, warmup, per-page encoding, query encoding,
allocated/reserved GPU memory peaks after warmup, package versions, and local
wall time. Its cost projection scales steady page encoding only, using reference
rates for L40S + 4 CPU cores + 32 GiB RAM. It excludes startup, local rendering,
downloads, storage, transfers and failures, and is not an invoice or exact
end-to-end estimate. The initial warmup's allocation peaks are not included in
the post-warmup GPU peak counters.

## Reproducibility

- Model revision: `498388f8f4c92af8d99fffeececd56c0a4c428d0`.
- Tencent source: `70b8a2be14de7285970a05ac0f670f768abad966`.
- Cloud image pins Torch 2.10.0/cu128, Torchvision 0.25.0, Transformers 5.13.1,
  PEFT 0.19.0 and Accelerate 1.12.0. The local BGE/ColQwen environment is unchanged.
- Default query augmentation and visual prompts come from the pinned official
  processor; RoPE deltas are reset before every page/query forward.

Offline tests validate artifact handling, negative MaxSim scores, restricted
candidate interpretation, incomplete-stream rejection, and Modal registration.
No GPU execution or retrieval quality is claimed until the user runs the cloud
pilot successfully.

References: [EVIE](https://huggingface.co/tencent/EVIE-4.5B),
[official inference code](https://github.com/Tencent/EVIE/blob/70b8a2be14de7285970a05ac0f670f768abad966/infer.py),
[Modal GPU](https://modal.com/docs/guide/gpu),
[Modal pricing](https://modal.com/pricing).

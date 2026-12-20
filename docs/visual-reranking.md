# EVIE + Qwen3-VL visual reranking

## Comparing the 8B model

Choose the pinned 8B reranker with `--model-size 8b`. For a full comparison:

```bash
uv run modal run scripts/modal_rerank_pilot.py --model-size 8b --all-dev
```

Optionally validate the same three pilot questions first:

```bash
uv run modal run scripts/modal_rerank_pilot.py --model-size 8b
```

The full 8B run can import compatible **8B** pilot scores. It never imports
2B scores. A direct full run without an 8B pilot starts at 0/4,520 pairs.
Both commands resume their own saved pairs if interrupted.

8B settings:

- Model: `Qwen/Qwen3-VL-Reranker-8B`.
- Revision: `b212dc8c91a8164aef1ea2de9c1a867611e75c04`.
- Official inference script checksum is identical to the 2B script.
- Native BF16 weights: 8,767,123,696 parameters, approximately **17.53 GB**.
  This is weight-file size, not total VRAM use.
- Same L40S, BF16, SDPA, one pair per forward pass, image limits, instruction,
  226 frozen Dev queries, EVIE candidates and top-20 reranking procedure.
- Host RAM reservation is 32 GiB for 8B; the existing 2B reservation is 16 GiB.
- Model files use `/cache/hf/8b/hub` in the existing named Volume, separate from
  the 2B Hub cache at `/cache/hf/hub`. No weights are installed on the Mac.
- Results: `data/results/evie-qwen3-vl-reranker-8b/dev/` for full Dev,
  `data/results/evie-qwen3-vl-reranker-8b/pilot_3_top20/` for the pilot.

The unchanged 2B commands and output paths remain available. An optional
local-only preparation command is:

```bash
uv run python scripts/rerank_dev.py --model-size 8b
```

This checks sources and prepares metadata, but makes no GPU/model API calls.
The 8B pilot has now completed on L40S. Checks verify that only model identity
and revision differ from the 2B input manifest, with identical questions and
candidate page mappings. All 60 pair scores and shared metrics were verified.

Measured on the same three questions (0, 5, 1585):

| Method | Recall@10 | MRR@10 | nDCG@10 | Mean pair seconds | Peak allocated CUDA GiB |
|---|---:|---:|---:|---:|---:|
| EVIE baseline | 0.0667 | 0.0370 | 0.0319 | — | — |
| EVIE + Qwen 2B | 0.2889 | 0.1310 | 0.1631 | 0.151 | 4.23 |
| EVIE + Qwen 8B | 0.2778 | 0.1444 | 0.1515 | 0.239 | 15.49 |

8B improves query 5 (nDCG@10 0 to 0.2197), but drops query 0 from the 2B
result of 0.1515 to 0; query 1585 changes from 0.3378 to 0.2346. Its pilot mean
nDCG is lower than 2B, while MRR is slightly higher. This sample is too small
to select a model for all Dev queries; the complete results below provide
the full-Dev comparison.

8B loaded once in 17.70 seconds; subsequent pilot queries reused the model.
Peak reserved CUDA memory was 16.51 GiB. Its mean pair time projects roughly
18 minutes for 4,520 pairs, excluding startup, rendering, transfer and other
overhead. This is a small-sample runtime projection, not a billing estimate.

## Completed 226-query comparison

Both full-Dev runs completed all 4,520 pairs. Their input manifests differ only
in model ID and revision; questions, EVIE top-20 candidates and inference
settings match. All 9,040 saved pair scores and cached PNG hashes were checked,
and ranked metrics were independently recomputed from Dev qrels.

| Method | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| EVIE original | 0.5573 | 0.6438 | 0.7332 | 0.6297 |
| EVIE + Qwen 2B | 0.5397 | 0.6410 | 0.7210 | 0.6188 |
| EVIE + Qwen 8B | 0.5704 | 0.6476 | 0.7662 | 0.6547 |

The 8B reranker improves mean nDCG@10 by 0.02499 over EVIE, while 2B decreases
it by 0.01085. For nDCG@10, 8B improves 77 questions, ties 95 and worsens 54
relative to EVIE. These paired counts do not establish statistical significance.
The 57 held-out Eval questions remain unused.

Recall@20 stays 0.7317 and Recall@50 stays 0.8230 for all three methods because
the same candidate sets are preserved. The no-hit@10 count is 23 for each.
The measured improvement primarily concerns ordering within the candidate head.

Full-run pair scoring totaled 654.10 seconds (10.9 minutes) for 2B and 1,098.88
seconds (18.3 minutes) for 8B. This excludes loading, rendering and transfers.
See [the full retrieval comparison](retrieval-comparison.md) for other methods
and the complete evaluation conventions.

## Initial 2B pilot

This bounded pilot scores 60 question/image pairs: three frozen English Dev
questions, each with EVIE's first 20 candidates. Query 0 is the inspected
example; two others are selected by a deterministic hash of Dev IDs, without
using relevance judgments. It is a smoke test, not a full-Dev benchmark.
The 57 Eval questions remain unused.

## Model and inference

- Model: `Qwen/Qwen3-VL-Reranker-2B`.
- Revision: `4bd860ac4f15ad1897a214615cccc700f8f71818`.
- Official inference script: `scripts/qwen3_vl_reranker.py` inside that snapshot,
  SHA256 `bd5d2f5d97fc4a738864d93f6b15d8850243e60da4484f3ea78867a46efdebd6`.
- One Modal L40S, BF16 weights, SDPA, one question/image pair per forward pass.
- Original PDF pages rendered locally at 144 DPI. The official image processor
  uses 4,096 minimum and 1,310,720 maximum pixels.
- The official instruction is retained: "Given a search query, retrieve relevant
  candidates that answer the query."

The model scores a question together with one page image. It does not take EVIE
vectors as input. The official binary head computes the yes-minus-no logit;
we convert that margin to float32 before applying sigmoid, and rank by the
margin to avoid saturation-induced ties. The display score is not a calibrated
probability of answer correctness. Equal margins retain the EVIE order.

Official message formatting and the binary head are reused. The tokenizer
wrapper fails on image-processing errors, missing images, or more than 8,192
input tokens. It does not use the official example's NULL fallback or silently
truncate content. No OCR text, reference answers, or qrels are sent to Modal.

## Run

Optional local preparation, with no model download or remote work:

```bash
uv run python scripts/rerank_evie.py
```

Run the actual 60-pair GPU pilot:

```bash
uv run modal run scripts/modal_rerank_pilot.py
```

## Full frozen Dev run

After the pilot, run all **226 English Dev questions**, each reranking the
same first 20 EVIE pages (4,520 question/image pairs):

```bash
uv run modal run scripts/modal_rerank_pilot.py --all-dev
```

The 57 held-out Eval questions are excluded. Inference settings, model revision,
instruction, image processing and candidate depth stay fixed. The full result
is evaluated against the matching 226-query EVIE baseline, including its
nDCG@10 of 0.6297; the baseline metrics are recomputed and checked before
the full report can be marked complete.

The full run reuses compatible pilot scores. Import verifies the inference
contract, split and source-ranking fingerprints, query text, page mapping,
PDF contents, PNG hash, and score values. The original pilot files remain intact.
With the completed 60-pair pilot, the first full invocation starts at
**60 / 4,520**, with **4,460** additional pairs across 223 questions.

The GPU class retains its model across queries, and a single background Mac
worker renders at most the next query's images while the current query is
scored. It does not render all 4,520 images into memory. Each pair is saved
atomically. Rerun the same `--all-dev` command after interruption to validate
and skip saved pairs. A fully completed cache makes no new remote calls.

Full results are stored separately:

```text
data/results/evie-qwen3-vl-reranker-2b/dev/
  inputs.json
  manifest.json                    # in_progress / complete, pair count
  pairs/<query_id>_<corpus_id>.json
  images/<corpus_id>.png
  remote/<query_id>.json
  rankings.jsonl
  baseline_per_query_metrics.csv
  per_query_metrics.csv
  summary.json                     # Same 226-query before/after metrics
```

Completion prints `Complete: 226 Dev queries, 4520 pair scores.` and updates
`manifest.json` to `status: complete`. The Modal App then ends normally.

For an optional local-only metadata/provenance check and pilot import:

```bash
uv run python scripts/rerank_dev.py
```

That Python command never launches Modal; use the `modal run ... --all-dev`
command for actual GPU inference.

The first invocation builds a pinned Linux image and caches approximately
4.26 GB of BF16 weights on a CPU worker. Model weights are stored in the named
Volume `multimodal-rag-qwen-reranker-cache`. The GPU worker loads the reranker
once and reuses it across all three questions. EVIE is not loaded.
The App ends after local processing completes; the model-cache Volume persists.

## Outputs and resume

```text
data/results/evie-qwen3-vl-reranker-2b/pilot_3_top20/
  inputs.json                    # Settings, query selection, PDF and PNG hashes
  images/<corpus_id>.png
  pairs/<query_id>_<corpus_id>.json
  remote/<query_id>.json          # GPU, versions, memory and batch timing
  model_cache.json
  rankings.jsonl
  baseline_per_query_metrics.csv
  per_query_metrics.csv
  summary.json
```

Each pair score is validated and committed atomically. The same command resumes
missing pairs after interruption; changed sources or settings fail explicitly.
Completed pairs are checked against the query, page, input fingerprint, image
hash, finite logit, sigmoid score, and token limit. A local writer lock prevents
concurrent runs from writing the same pilot. A fully cached pilot makes no new
cache-preparation or GPU calls.

The first 20 EVIE candidates are reordered; ranks 21–50 keep their original
order. Candidate coverage is unchanged. Recall@20 and Recall@50 must therefore
match the baseline, while Recall@5/10, MRR, and nDCG may change. Shared page-level
evaluation uses positive grades > 0 and linear-gain nDCG at K = 1, 5, 10, 20, 50.

Pair timing includes preprocessing and GPU inference, and the first pair is
cold. Loading, rendering, startup, transfer, and storage are separate costs.
The pilot's per-pair timing can inform a 4,520-pair full-Dev run, but three
questions cannot establish full-Dev accuracy or a precise runtime/cost estimate.

## Measured pilot result

The selected Dev IDs were **0, 5, 1585**. All 60 pairs completed on L40S;
the second and third queries reported `model_reused=True`. An initial tensor
format incompatibility was fixed by requesting `return_tensors="pt"` for all
multimodal fields. The completed run used the existing downloaded model cache.

| Method on these same 3 questions | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| EVIE baseline | 0.0667 | 0.0370 | 0.0319 |
| EVIE + Qwen3-VL-Reranker-2B, top 20 | 0.2889 | 0.1310 | 0.1631 |

| Query ID | Baseline nDCG@10 | Reranked nDCG@10 |
|---:|---:|---:|
| 0 | 0.0956 | 0.1515 |
| 5 | 0.0000 | 0.0000 |
| 1585 | 0.0000 | 0.3378 |

These questions have a much lower EVIE baseline than the full Dev mean. The
pilot's 0.1631 must not be compared directly with the 226-question EVIE score
of 0.6297. All candidate sets, untouched tails, pair identities, and query
metrics were independently checked against the source rankings and Dev qrels.

Measured pair scoring totaled 9.04 seconds, averaging 0.151 seconds per pair,
including the cold first pair. Model loading took 3.70 seconds. Peak allocated
CUDA memory was 4.23 GiB (reserved 4.28 GiB). The successful local invocation
after preparation took 43.82 seconds including cloud scheduling, cache checking,
loading, transfer, and evaluation; this is not billable GPU time or an invoice.

Multiplying the observed pair average by 4,520 gives about 11.4 minutes of
pair scoring for a full-Dev top-20 rerank. This excludes startup, rendering,
transfers and failures, and the three-question sample is not representative
enough to guarantee that runtime. The full-Dev measurements above supersede
this pilot projection.

## Sources

- [Official model and usage](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B).
- [Pinned official inference implementation](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B/blob/4bd860ac4f15ad1897a214615cccc700f8f71818/scripts/qwen3_vl_reranker.py).

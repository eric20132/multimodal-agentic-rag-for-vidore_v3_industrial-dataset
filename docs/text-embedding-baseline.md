# Text embedding baseline: input preparation

The initial candidate was `BAAI/bge-small-en-v1.5`. Its model configuration
specifies a 512-token positional limit and 384-dimensional embeddings. This
stage measures inputs only; no embedding model weights or vectors are loaded.

## Measure page lengths

```bash
uv run python scripts/inspect_token_lengths.py
```

The script downloads only six tokenizer/configuration files to
`data/models/hf_cache/`. The default revision is pinned to
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`; use `--revision` to change it.
The initial discovery run resolved `main` to this same commit. The report records
the resolved commit and Transformers version for reproducibility.

`measure_pages()` reads the raw native PDF text through the model tokenizer,
with truncation and padding disabled. It does not use BM25's regular expression
tokenizer or preprocessing. The input limit is the minimum of the tokenizer,
model-position, and Sentence Transformers configuration limits. For this model,
two special tokens leave a budget of 510 content tokens.

Outputs now use model-specific directories (replaced on rerun):

- `data/reports/text_embedding/<model-name>/page_token_lengths.csv`: source IDs, full content
  counts, counts including special tokens, and overflow status for every page.
- `data/reports/text_embedding/<model-name>/token_length_summary.json`: configuration and
  aggregate statistics. No questions, answers, or qrels are read.

## Initial local result (2026-12-15)

| Item | Result |
|---|---:|
| Total pages | 5,244 |
| Pages with non-whitespace text | 5,039 |
| Pages without text | 205 |
| Nonempty pages exceeding 512 tokens including specials | 2,161 (42.89%) |
| Nonempty content token median | 426 |
| Nonempty content token P95 | 1,283.2 |
| Maximum content tokens | 4,227 |

These small-model results motivated checking a longer-context model before
implementing chunking. The original report in the parent directory is retained
as a historical output; new runs do not overwrite another model's results.

## BGE-M3 input-length check

```bash
uv run python scripts/inspect_token_lengths.py --model-id BAAI/bge-m3
```

The model/tokenizer revision is pinned to
`5617a9f61b028005a4858fdac845db406aefb181`. Add `--local-files-only` after the
first download to run without network access. No model weights are downloaded.
This model uses a different tokenizer, so its token counts must be measured
independently. Its Sentence Transformers input limit is 8,192 tokens, including
two special tokens (8,190 content tokens). The positional table has 8,194 rows;
that is not the usable sequence length, so the script also checks the tokenizer
and sentence configuration limits.

Local result (2026-12-15):

| Item | Result |
|---|---:|
| Nonempty pages | 5,039 |
| Pages exceeding the input limit | 0 |
| Content token median | 459 |
| Content token P95 | 1,353.1 |
| Maximum content tokens | 7,821 |
| Maximum including special tokens | 7,823 |

For this snapshot, full-page native text fits BGE-M3 without length-driven
chunking. The next step is a small full-page dense-embedding resource test,
including a long page, before indexing all pages. Input fit does not establish
retrieval accuracy or local inference feasibility. Model weights, dense vectors,
and resource measurements are not part of this tokenizer-only check.

## Probe full-page dense encoding

```bash
uv run python scripts/probe_bge_m3.py
```

The first run downloads the pinned `pytorch_model.bin` (about 2.3 GB) into the
same Hugging Face cache. Only the official model weights and configuration are
loaded, with `weights_only=True`; no repository code is executed. Later runs can
use `--local-files-only`. `--device auto` selects MPS when available, otherwise
CPU; `--device cpu` and `--device mps` select explicitly.

This probe uses Transformers `AutoModel`, batch size 1, SDPA attention, FP16
on MPS or FP32 on CPU, eval mode, and inference mode. It selects the shortest,
nearest-median, and longest nonempty page from the token-length report. A short
warmup is excluded from the three measured page timings. The full text is
tokenized again without truncation; changed lengths or overlength input fail.
Dense embeddings use the CLS token and float32 L2 normalization, following
the model's dense embedding / CLS-pooling configuration:
https://huggingface.co/BAAI/bge-m3

Outputs under `data/reports/text_embedding/bge-m3/`:

- `embedding_probe.json`: sample IDs, encoding times, device, dtype, and memory.
- `probe_embeddings.npy`: three float32 vectors of dimension 1,024; vector rows
  are linked to page IDs in the JSON report.

Process peak RSS is a cumulative high-water measurement. MPS current and driver
allocations are observed after each page, not GPU peak memory, total Mac memory,
or directly additive to RSS. Timings include tokenization, transfers, inference,
normalization, and returning vectors to CPU. Three samples establish basic
execution feasibility only; they do not measure retrieval quality or justify
a full-corpus runtime estimate. No query or qrels is used in this probe.

### Local probe result (2026-12-15)

Successful on a 16 GiB M2 Mac using MPS, FP16, batch size 1, Torch 2.15.0,
and Transformers 5.27.1. All three full inputs completed without truncation;
the saved float32 vectors have shape `(3, 1024)`, finite values, and unit norms.

| Sample | Corpus ID | Tokens including specials | Encode seconds |
|---|---:|---:|---:|
| Short | 659 | 9 | 0.247 |
| Near median | 669 | 461 | 0.472 |
| Longest | 2335 | 7,823 | 10.509 |

Model loading took about 6.33 seconds after download. The initial weight download
took about 10 minutes 45 seconds and is cached for later runs. Observed process
peak RSS was about 2.01 GiB; after the longest page, MPS current tensor allocation
was about 1.06 GiB and driver allocation about 2.10 GiB. These are different,
potentially overlapping measurements and must not be added or treated as GPU peak.

Transformers reports unused `pooler.dense` weights because the probe explicitly
disables the model's optional dense/tanh pooler. BGE-M3 dense encoding uses the
raw final-layer CLS token followed by normalization, not that pooler. The probe
has not yet generated a complete page index or measured retrieval quality.

## Encode the full page corpus

```bash
uv run python scripts/embed_pages.py
```

This offline job reuses cached model weights and encodes every nonempty native
text page with the same pinned model, CLS pooling, normalization, MPS FP16
(or CPU FP32), SDPA, and batch size 1 as the probe. No page is truncated, no
chunking is applied, and no query, answer, or qrels is read. The three probe
pages are encoded again with the complete corpus for consistent bookkeeping.

Outputs under `data/embeddings/bge-m3/native_pages/`:

- `embeddings.npy`: float32 matrix with one normalized 1,024-dimensional vector
  per nonempty page, stored using a NumPy memory-mapped file.
- `pages.jsonl`: one metadata record per vector row, sorted by corpus ID. Includes
  `vector_row`, source IDs, PDF filename, page index, and SHA-256 of the raw text.
- `manifest.json`: settings, input-metadata fingerprint, completed row count,
  cumulative encoding time, per-session measurements, and completion status.

The corpus has 5,039 nonempty pages. The 205 empty-text pages remain in the
extracted JSONL, and their exclusion does not remove them from evaluation qrels.
Consumers must require manifest `status == "complete"` before using this index.

Every 25 pages, vectors are flushed before the manifest checkpoint advances.
Rerunning the same command resumes from the last saved contiguous prefix,
recomputing the last uncommitted block (up to 25 rows) after interruption. Completed stores
are validated and reused without loading the model. Changed input text, row
mapping, model, software versions, or inference settings are rejected rather
than mixed with existing vectors. To intentionally build a different index,
use `--output-dir <new-directory>`; `--device cpu` selects CPU explicitly.

Encoding time includes each session's page loop and checkpoint overhead, but
excludes model loading and warmup. Process RSS and MPS readings have the same
limitations as the probe. Full-corpus encoding does not measure retrieval quality.

### Complete corpus verification (2026-12-16)

The offline MPS FP16 run completed all 5,039 nonempty pages in one session.
The encoding loop took 2,789.19 seconds (46.49 minutes), excluding model loading
and warmup. The vector matrix is `(5039, 1024)` float32; its NPY file is
20,639,872 bytes (about 19.68 MiB). The 205 empty-text pages were excluded.

Every vector is finite and unit normalized (maximum norm deviation about
1.19e-7). Every metadata row was checked against the original extracted text
hash and the corpus document/page mapping. IDs are unique and cover exactly
all nonempty source pages. The completed store passed the existing-store
validation without re-encoding. `manifest.json` reports `status: complete` and
`completed_rows: 5039`. Retrieval evaluation remains the next step.

## Encode development questions and evaluate exact retrieval

```bash
uv run python scripts/benchmark_dense.py
```

`benchmark_dense.py` reuses the complete page index and cached model. It encodes
only the frozen 226 English development questions, without reference answers or
instruction prefixes. Query encoding matches the page model revision, inference
dtype, software versions, CLS pooling, and normalization. Overlength questions
raise an error rather than being truncated. The final evaluation questions are
not encoded or searched.

`search_dense.py` validates the complete page index and performs exact NumPy
inner-product search over the normalized float32 page/query vectors (cosine
similarity). Equal scores are ordered by corpus ID. Results retain the same
page metadata and opening-text snippets as BM25. Native text hashes and page
identities are checked, and the searchable page populations must match BM25.

The runner calls the same `evaluate_queries()` and `score_ranking()` used by the
BM25 benchmark. It searches once per question, retrieves 50 pages, and scores
prefixes at K=1,5,10,20,50, with macro averages and linear nDCG gains. Qrels are
used only by the scorer. Comparison requires the same split hash, question
count, page count, and metric conventions.

Outputs under `data/results/bge-m3/dev/` (replaced on rerun):

- `query_embeddings.npy`: 226 normalized question vectors, each 1,024 dimensions.
- `queries.jsonl`: vector-row/query-ID mapping, question hashes, token counts,
  and query encoding / lookup times.
- `rankings.jsonl`: each question's top-50 pages, scores, and source metadata.
- `per_query_metrics.csv` and `summary.json`: per-question and average metrics.
- `comparison_with_bm25.csv`: aggregate metrics and absolute BGE-M3 minus BM25 deltas.
- `per_query_comparison.csv`: paired per-question metrics for failure analysis.

Online search timing includes query encoding, device transfers, exact scoring,
sorting, and snippets; model loading and offline document encoding are excluded.
Encoding and lookup times are also reported separately. This is one sequential
pass after a short warmup; the earlier BM25 run had no warmup, so these timings
are descriptive rather than a controlled speed comparison. No retrieval
parameters or fusion settings are tuned by this runner.

### Initial development comparison (2026-12-16)

All 226 Dev questions were encoded into finite, normalized float32 vectors of
shape `(226, 1024)`. Question lengths were 10-49 tokens including special tokens;
none were truncated. All 11,300 ranked page results were independently checked
against exact cosine scoring, and all 1,130 metric rows were recomputed against
Dev qrels. No final evaluation question was used.

| K | BM25 Recall | BGE-M3 Recall | BM25 MRR | BGE-M3 MRR | BM25 nDCG | BGE-M3 nDCG |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.2566 | 0.1907 | 0.4513 | 0.3805 | 0.4270 | 0.3540 |
| 5 | 0.4381 | 0.3948 | 0.5432 | 0.4805 | 0.4534 | 0.3886 |
| 10 | 0.5172 | 0.4736 | 0.5532 | 0.4951 | 0.4739 | 0.4111 |
| 20 | 0.5792 | 0.5559 | 0.5562 | 0.5020 | 0.4946 | 0.4387 |
| 50 | 0.6624 | 0.6729 | 0.5586 | 0.5052 | 0.5210 | 0.4722 |

This full-page dense configuration underperforms BM25 at the primary cutoffs.
Recall@10 decreases by 4.36 percentage points and nDCG@10 by 6.28 points.
Recall@50 increases by 1.06 points. There are 57 zero-hit questions at K=10
(BM25: 52), and 13 at K=50 (BM25: 24). For per-query Recall@10, 41 questions
improve, 129 tie, and 56 worsen. These are descriptive Dev results, without
statistical significance testing, not evidence about all embedding models or
chunking configurations. The causes require failure analysis.

The measured online search latency is P50 29.37 ms and P95 38.71 ms, including
question encoding. Query encoding alone is P50 26.89 ms and P95 35.16 ms; lookup
is P50 2.11 ms and P95 4.03 ms. The model loaded in about 9.59 seconds, excluded
from online timing. BM25 timing used a different run/warmup protocol, so latency
differences are not treated as a controlled performance comparison.

## Token-window chunking ablation

Keep the original native text, BGE-M3 revision, FP16 inference, CLS pooling,
normalization, and frozen questions unchanged. The changed document representation
uses a maximum input of 512 tokens including two special tokens: 510 content
tokens, with 64 content tokens overlapping adjacent windows (stride 446).
Windows never cross PDF page boundaries. No text cleanup or table reconstruction
is applied. A final overlap-only window is not created.

```bash
uv run python scripts/embed_chunks.py
uv run python scripts/benchmark_chunks.py
```

The encoder tokenizes each original page without truncation, then slices the
original token IDs. It explicitly verifies the pinned model's BOS/content/EOS
format and adds those two special tokens to each window. It does not decode
token IDs into text and re-tokenize them. Character offsets reference raw page
text and are used for preview snippets; token spans use zero-based, end-exclusive
content-token positions.

There are 9,857 chunks over 5,039 nonempty pages. The 2,740 single-window pages
reuse their validated original page vector because the exact model input is
unchanged. The 7,117 windows from longer pages require new encoding. Both vectors
and chunk metadata are checkpointed every 100 rows. The same command resumes
the last saved prefix if interrupted. The original page index remains intact.

Chunk outputs under `data/embeddings/bge-m3/native_chunks_512_64/`:

- `embeddings.npy`: one normalized vector per chunk.
- `chunks.jsonl`: row/chunk/page IDs, token and character spans, raw text hash,
  and whether the original page vector was reused.
- `manifest.json`: complete encoder settings and checkpoint state.

Evaluation reuses the exact 226 question vectors from the full-page experiment,
checking their IDs, text hashes, model revision, dtype, pooling, and split. Every
chunk receives a cosine score, then each page receives its maximum chunk score.
Only after this aggregation are the top 50 unique pages selected. This avoids
the error of taking 50 chunks and then deduplicating into fewer than 50 pages.
Each result includes the winning chunk ID and a source-text preview.

Scores use the same qrels and metric function as both previous baselines.
Outputs under `data/results/bge-m3-chunks-512-64/dev/` include `summary.json`,
`rankings.jsonl`, `per_query_metrics.csv`, and `comparison.csv` (comparisons against
both full-page BGE-M3 and BM25). Questions are not re-encoded, so reported timing
covers lookup/aggregation only and must not be compared with earlier end-to-end
search latency. The 57 final evaluation questions remain unused.

Max aggregation can favor pages with more chunks because they have more chances
to match. This is part of the recorded retrieval configuration, not proof that
all smaller chunks are better. These initial window/overlap settings are an
untuned Dev ablation, not a selected production configuration.

### Initial chunking result (2026-12-16)

All 9,857 chunk vectors are complete, finite, unit normalized, and 1,024
dimensions. Every nonempty page's token windows cover its full content without
gaps; all inputs include at most 512 tokens including specials. All 2,740 reused
vectors are bit-identical to their original page vectors. The encoding/reuse
loop took 948.89 seconds (15.81 minutes), excluding preparation, load, and warmup.
The vector NPY file is 40,374,400 bytes (about 38.50 MiB).

| Metric | BM25 | Whole-page BGE-M3 | Chunk BGE-M3 |
|---|---:|---:|---:|
| Recall@5 | 0.4381 | 0.3948 | 0.3992 |
| Recall@10 | 0.5172 | 0.4736 | 0.4989 |
| MRR@10 | 0.5532 | 0.4951 | 0.5343 |
| nDCG@10 | 0.4739 | 0.4111 | 0.4423 |
| Recall@20 | 0.5792 | 0.5559 | 0.5833 |
| Recall@50 | 0.6624 | 0.6729 | 0.6878 |

Chunking improves Recall@10 by 2.53 percentage points and nDCG@10 by 3.12
points over whole-page dense retrieval. It still trails BM25 by 1.83 and 3.16
points respectively. Recall@20 and Recall@50 exceed BM25 in this Dev run.
Zero-hit questions at K=10 decrease from 57 (whole-page dense) to 52, equal
to BM25. These observations are not statistical significance claims.

All 226 rankings were independently recomputed using dictionary-based
max-per-page aggregation, verifying 11,300 unique-per-query page results and
all 1,130 metric rows. All 42 automated tests pass. The reported lookup-only
latency is P50 1.99 ms / P95 2.33 ms; query encoding is cached and excluded, so
this is not evidence of an end-to-end speed improvement. The 57 Eval queries
remain unused. Keep both dense configurations for the later visual comparison.

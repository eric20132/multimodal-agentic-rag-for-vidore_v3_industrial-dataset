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

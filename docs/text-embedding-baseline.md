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

# Voyage 4 Large page embeddings

This experiment replaces the BGE-M3 whole-page text encoder with the hosted
`voyage-4-large` model. It uses the same 5,039 nonempty native-text pages from
the 5,244-page collection. Empty pages are excluded; full pages are neither
chunked nor silently truncated. No questions, reference answers, or qrels are
included in document encoding. Existing BGE-M3 and ColQwen indexes are preserved.

## Credentials and first run

Create a Voyage API key and set this variable in the project-root `.env`:

```dotenv
VOYAGE_API_KEY=your-key-here
```

The script loads this file only when actual encoding is requested. An existing
shell variable takes precedence. Values are not interpolated, printed, written
to manifests, or sent anywhere except the official HTTPS authentication header.
`.env` is gitignored; `.env.example` contains no credentials.

Preview without reading `.env`, creating an index, or making network calls:

```bash
uv run python scripts/embed_voyage_pages.py --dry-run
```

Encode at most **three additional pages** (also the default without arguments):

```bash
uv run python scripts/embed_voyage_pages.py --limit 3
```

The first run should report `Encoded 3/5039`, token usage, and `Paused`.
This tests document embedding, response validation, and storage. It does not
test query embedding or retrieval quality. Repeat `--limit 3` to encode three
more pages, not to set the total to three.

Once the small run succeeds, continue in the same output directory:

```bash
uv run python scripts/embed_voyage_pages.py --all
```

Completed batches are reused. If all pages are complete, re-running validates
the store and makes no API call. A file lock prevents simultaneous writers.

## Requests and limits

- Endpoint: `POST https://api.voyageai.com/v1/embeddings`.
- `model="voyage-4-large"`, `input_type="document"`, `output_dimension=1024`,
  `output_dtype="float"`, `truncation=false`.
- Requests contain up to 64 page texts and 80,000 total UTF-8 text bytes. A
  28,000-byte per-page guard rejects unusually long inputs before submission.
  These are conservative byte guards, not exact Voyage tokenizer counts. The
  service still enforces its token limits; overlength inputs fail instead of
  being silently cut off. Current native pages have at most 9,256 UTF-8 bytes.
- Requests are sequential. A minimum 20 seconds between request starts is a
  conservative default, not a claim about your account's quota. HTTP 429 and
  transient service/connection errors trigger bounded exponential retries,
  considering numeric `Retry-After` headers. Permanent errors stop promptly.
- If your dashboard permits faster requests, adjust the interval, for example
  `--all --request-interval 2`. This changes scheduling, not vector settings.
- The API key, HTTP response bodies, and input texts are not printed on errors.

Each ordinary request may contain many texts. This is **not** Voyage's separate
asynchronous Batch API. Free-token eligibility and remaining balance depend
on the account. The script does not query the dashboard or guarantee zero cost.
Official pricing states that free credits do not apply to the asynchronous
Batch API: https://docs.voyageai.com/docs/pricing.

## Output and recovery

Default directory: `data/embeddings/voyage-4-large/native_pages/`.

| File | Purpose |
|---|---|
| `embeddings.npy` | Preallocated `(5039, 1024)` float32 matrix, about 19.7 MiB |
| `pages.jsonl` | Vector row, corpus ID, document ID, PDF filename, zero-based page number, text hash |
| `manifest.json` | Encoder settings, input fingerprint, completed prefix, request usage and timing |
| `.writer.lock` | Prevents concurrent writes; the file can remain after the process exits |

Only rows **before `completed_rows`** in the manifest are valid. Remaining rows
are placeholders until the run finishes. The standard vector-store loader
rejects an incomplete index. Both input text hashes and encoder settings are
checked before resuming, preventing accidental mixing of sources or models.

Response indices restore the input order even if results arrive out of order.
Every batch must have the correct count and dimensions, finite values, and
approximately unit-length vectors. Small normalization rounding differences
are removed in float32 before storage. Vectors are flushed before the manifest
atomically advances to the next completed row.

`api_usage.committed_tokens` totals the service's `usage.total_tokens` for
successfully saved batches. It is not a local-tokenizer estimate or the
account's total bill. If a response is lost, or the process crashes after a
successful request but before its checkpoint, a retry may process the same
texts again; such usage may not appear in the committed counter. The dashboard
is authoritative for quota and billing.

The remote model name is a provider-managed alias rather than a pinned local
weights revision. Returned model metadata is recorded when the API supplies it.

## Next evaluation step

After the document store is complete, encode the frozen 226 Dev questions with
the same Voyage model using `input_type="query"`. BGE-M3 query vectors cannot
search Voyage document vectors merely because both have 1,024 dimensions.
Then reuse exact cosine retrieval and the same page qrels at K=1,5,10,20,50;
compare standalone text retrieval before testing fusion with ColQwen. The
current script intentionally encodes documents only; the 57 Eval questions
remain unused.

## Verification

Tests mock HTTP responses and credentials. They cover request parameters,
response ordering and invalid vectors, retry/error handling, and resuming after
a simulated interrupted batch. No real credentials or live API calls are used.

Official API reference: https://docs.voyageai.com/reference/embeddings-api.

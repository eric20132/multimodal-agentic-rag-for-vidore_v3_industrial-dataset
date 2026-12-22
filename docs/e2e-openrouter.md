# Local retrieval and free OpenRouter generation

This pilot uses **ColQwen2 on Mac MPS**, fresh question encoding and exact
search over all 5,244 page embeddings. It has no reranker. It is a separate
baseline from EVIE + Qwen3-VL-Reranker-8B; the latter's unquantized weights
do not fit this 16 GiB Mac. No Modal calls are made.

Copy `OPENROUTER_API_KEY=` into the project's local `.env` and set your key.
Never commit or paste the key. All approved model IDs end in `:free` and
there are no paid fallbacks. Free endpoint availability and quotas vary.

```bash
uv run python scripts/e2e_openrouter.py --query-id 0 --top-k 5
```

Default generator: `nvidia/nemotron-3.5-super-vl:free`.
Default VLM judge: `google/gemma-4-31b-it:free`.
Inputs to generation are the question, five retrieved page images and source
IDs, **not** reference answers or qrels. Reference answers are loaded only
after generation for evaluation. The judge sees the same evidence images,
candidate answer and reference answer. JSON contains dimension-wise 0–2
judge ratings and reasons; these are subjective pilot ratings, not official
ViDoRe generation metrics or proven correctness.

To prepare locally without API calls:

```bash
uv run python scripts/e2e_openrouter.py --query-id 0 --top-k 5 --prepare-only
```

Outputs are saved under
`data/results/e2e-openrouter/colqwen2/query_<id>/<UTC timestamp>/`:

- `retrieval.json`: actual ranked pages, model settings and local timings.
- `images/*.png`: supplied evidence; viewer page = zero-based page index + 1.
- `generation.json`: answer text, completion status, usage, first-answer time.
- `checks.json`: JSON/citation validation and qrels-based retrieval coverage.
- `judge.json`: independent model assessment, completion/format validity.
- `reference_evaluation_only.json`: reference withheld from generation.
- `timing.json`: live E2E or explicitly labeled resumed-component timing.
- `report.md`: readable report, links to evidence and human-review checklist.
- `attempt_history.jsonl`: failed attempts; no fabricated answers or scores.

If an endpoint fails, the script stops and preserves completed stages. To
resume the **same experiment** without repeating local retrieval/generation:

```bash
uv run python scripts/e2e_openrouter.py --resume data/results/e2e-openrouter/colqwen2/query_0/REPLACE_WITH_TIMESTAMP
```

Resumed runs are explicitly not live E2E measurements. To measure a fresh
complete run, use `--query-id` again. A non-`stop` finish reason or empty
answer is incomplete; inspect the saved response rather than scoring it as
a successful answer. Do not delete/retry successful API stages casually.

An explicitly chosen alternative comparison is available:

```bash
uv run python scripts/e2e_openrouter.py --query-id 0 --top-k 5 --generator gemma
```

This uses Gemma 4 31B generation and Gemma 4 26B A4B judging. The two models
share a family, so their errors may be correlated. This is not a substitute
for the requested Nemotron experiment, and no automatic fallback occurs.

`--generator gemma-small` explicitly selects Gemma 4 26B generation and 31B
judging. `--judge gemma-small` can explicitly select the smaller judge when
needed. Using the same generator/judge model is marked in the judge record
and is less independent; do not present its scores as external validation.

## First attempted run

Dev question 0, top five, was actually searched on Mac twice. The requested
Nemotron endpoint returned HTTP 503 three times. The authorized Gemma 31B
comparison returned upstream HTTP 429 twice, and Gemma 26B returned upstream
429 once. No generated answer was obtained. A separate key-quota lookup
confirmed the daily free request quota was not exhausted; this does not
guarantee upstream capacity. Do not infer a generation-quality score or a
successful E2E duration from these failures. See
[the pilot summary](e2e-openrouter-pilot-results.md).

Program checks establish only that output is well formed and citations point
to supplied pages. They do not establish semantic correctness or evidence
support. A `null`/invalid judge assessment is not a passing score. Human review
remains pending until an actual person reviews the claims and page images.
Assistant visual spot-checks, if present, are labeled separately and are not
claimed as human annotations. Inspect numbers, units, equipment identity,
missing answer points, actual citation support and justified abstention.

Timing excludes judging from answer latency. Model initialization is reported
separately; network/provider queueing is included in generation latency.
Reasoning tokens are not treated as first visible answer text. A single Dev
question is a diagnostic, not an overall answer-quality or P95 measurement.
The previous L40S warm retrieval measurement cannot simply be substituted to
claim measured Modal E2E latency; a later live Modal + OpenRouter run is needed.

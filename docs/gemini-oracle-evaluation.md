# Google AI Studio Gemini oracle-evidence pilot

Set `GEMINI_API_KEY` in the local `.env` (never commit the actual key).
The client also accepts `GOOGLE_API_KEY`. Calls use the Gemini Developer
API with the key in a header, never in the URL or saved artifacts.

```bash
uv run python scripts/gemini_oracle.py --query-id 0
```

Default generator and judge: `gemini-3.5-flash-lite`, the successfully
tested model. Explicit selection is:

```bash
uv run python scripts/gemini_oracle.py --query-id 0 --generator gemini-3.5-flash-lite --judge gemini-3.5-flash-lite
```

Each invocation creates a fresh directory and performs at most one
generation and one judge request; no automatic retries or model fallbacks.
Google lists free tiers for these models, but the script cannot determine
the account's billing tier. Actual billing follows the configured project.
There are no Modal GPU calls, grounding tools, batch jobs or deployments.

## Controlled evidence and evaluation

The latest saved Glimmer oracle images for this Dev question are reused.
Before any generation, Python verifies the question, all positive qrels
and the SHA-256 of each PNG. For query 0 this is ten pages, not extracted
PDF text. The generator receives only the same generation prompt, question,
source labels and inline images. Reference answers are read and sent only
after generation, to the separate judge request with the candidate and images.

REST `generateContent` requests use JSON output schemas. Python additionally
checks completion status, ignores thought parts, validates answer citation
IDs and validates the judge's ordinal 0–2 scores. Correctness includes both
errors and omissions; completeness diagnoses missing information;
faithfulness and citation support evaluate against the supplied images.
These remain custom LLM rubric scores, not computed Ragas metrics.

Same-model judging is explicitly labeled, and different Gemini variants
still share a family. A valid schema or perfect subjective judge score
is not proof of answer correctness. Actual human annotation remains pending.
Nonstreaming request time includes provider/network time; first-token
latency is not measured. Truncated/blocked/empty answers are unscored.

Outputs under `data/results/gemini-oracle/query_<id>/<UTC timestamp>/`
include hashed inputs, images, prompt versions, returned model identity,
token usage, generation, program checks, judge, report and errors when present.
Raw credentials and provider error bodies are never saved.

## Actual first attempts

The authenticated model-list request succeeded and both selected model IDs
were returned. The ten-image generation requests nevertheless returned
HTTP 503 for both models:

- `20261222T031119093647Z`: Gemini 3.8 Flash.
- `20261222T031155660155Z`: Gemini 3.5 Flash-Lite.

No answer or four-dimensional quality scores were obtained from these
attempts. Listing models successfully does not prove generation quota or
availability. HTTP 503 alone does not identify an exact root cause.

## Successful ten-image test

A single-image diagnostic with Gemini 3.5 Flash-Lite then read the corpus
166 table title correctly. A subsequent full ten-image run with the output
cap reduced from 8,192 to 4,096 completed:
`20261222T031307060626Z`. This does not prove the cap change caused success.

- Generation: 2.633 seconds, 11,492 prompt tokens (11,020 image tokens),
  165 output tokens. The answer is short; this timing is not evidence of
  equivalent-quality speedup over a much longer Glimmer answer.
- Same-model judge: 4.684 seconds; valid schema. Correctness 1/2,
  completeness 1/2, faithfulness 2/2, citation support 2/2.
- Answer JSON and citation-ID checks passed, but the answer cited only
  corpus 214 and claimed insufficient component-role evidence. Corpus
  166 visibly supplies pneumatic-system and N2-bottle roles, so the
  answer omits available facts. The perfect faithfulness rating is
  subjective and should be treated cautiously.
- No retrieval or Modal GPU was used. No overall generation accuracy can
  be inferred from one question or from same-model judging.

[Successful run report](../data/results/gemini-oracle/query_0/20261222T031307060626Z/report.md)

## Replay retrieved pages instead of qrels-positive evidence

To compare supplied page counts, keep the ranking/model/prompt fixed:

```bash
uv run python scripts/gemini_oracle.py --query-id 0 --retrieval-file data/results/glimmer-e2e/single-a100/query_0/20261221T073602709685Z/retrieval.json --top-k 20
```

Use `--top-k 10` for the matched baseline. This replays the saved EVIE +
Qwen8B final ranking and renders those pages at 144 DPI; it does not run
fresh retrieval or require Modal GPU. Source PDF hashes are verified.
Oracle mode still supplies all positive pages, while replay mode never
uses qrels to select images. Outputs are separated under
`data/results/gemini-retrieved/top_<k>/query_<id>/<timestamp>/`.

The actual query-0 pair improved positive-qrel coverage from 0/10 to 6/10,
but generation still did not supply the reference's component roles. The
same-model judge's top-20 full marks conflict with the omitted facts.
Schema validity does not imply semantic evaluation validity.
[Comparison and review](../data/results/gemini-retrieved/comparison_query_0.md)

## One-page table-reading diagnosis

```bash
uv run python scripts/gemini_single_page.py --corpus-id 166
```

This makes two separate Gemini 3.5 Flash-Lite requests with one verified
image: (1) the unchanged original question/generation prompt, and (2) a
neutral table-row extraction task. Neither request supplies reference
answers or target component names. Results are saved under
`data/results/gemini-single-page/corpus_166/<timestamp>/`.

The actual run `20261222T034233987402Z` recovered both Table 3 power-source
rows in both requests. Basic reading of those rows works in this isolated
case, suggesting multi-page evidence utilization deserves investigation.
This is not perfect table extraction: Table 2 names were taken from its
part/specification column rather than Nomenclature. The extraction task
also changes the prompt, so compare the unchanged QA request separately.
No new LLM judge rating or aggregate accuracy is claimed.

References: [model catalog](https://aistudio.google.com/docs/models),
[image inputs](https://aistudio.google.com/docs/image-understanding),
[pricing and free tiers](https://aistudio.google.com/docs/pricing).

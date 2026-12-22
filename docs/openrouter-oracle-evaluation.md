# OpenRouter qrels-positive visual generation

```bash
uv run python scripts/openrouter_oracle.py --query-id 0
```

Requires local `OPENROUTER_API_KEY` and an existing Glimmer oracle run
with hashed evidence images. It reuses the latest oracle input for the
chosen Dev question, verifies all positive qrels are present and image
checksums match, and supplies the same ten images for query 0. No local
retrieval or Modal GPU is used. Reference answers are sent only to the
judge after generation, not to the generator.

One attempt per free generator route is made in order: Nemotron Super VL,
Gemma 31B, Gemma 26B, Nemotron Nano Omni, then `openrouter/free`.
The latter chooses a compatible model dynamically; returned identity is
recorded. No paid fallbacks or repeated retries are used. Availability
does not imply document-reading quality.

If generation completes, Python validates JSON and citation IDs, then
tries available free VLM judges, avoiding the explicit generating model.
Actual returned model identities are compared and same-model judging is
labeled rather than assumed independent. Ratings are custom ordinal
0–2 correctness (including omissions), completeness, faithfulness, and
citation support, plus optional abstention. They are not computed official
Ragas scores. Invalid judgments remain unscored. Human review is pending.

Results, images, API attempt history and report are saved in
`data/results/openrouter-oracle/query_<id>/<UTC timestamp>/`.
Re-executing creates a fresh test and sends new requests.

## Actual retry result

The run `20261222T023939185625Z` used all ten positive images from the
previous Glimmer oracle control. Nemotron Super VL, Nano Omni and the free
router returned HTTP 503; both Gemma endpoints returned HTTP 429 with an
upstream-provider/rate-limit indication. All five generation routes failed.
No generated answer or quality scores exist for this run. These errors
show request availability failure, not poor generation quality or proof
that the key itself is invalid. Raw provider error bodies and keys are
never printed or saved.

[Actual attempt report](../data/results/openrouter-oracle/query_0/20261222T023939185625Z/report.md)

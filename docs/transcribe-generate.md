# Question-independent visual transcription and text-only RAG

```bash
uv run python scripts/transcribe_generate.py --query-id 0
```

Requires local `GEMINI_API_KEY` and `OPENROUTER_API_KEY`, and an existing
oracle run with verified images. It processes the same ten positive-qrel
pages for query 0 as a bounded pilot, not the full 5,244-page corpus.

## Stages

1. Gemini **3.8 Flash** sees one page image at a time, its source labels,
   and a fixed question-independent transcription prompt. It receives
   neither the question nor a reference answer. It is asked to preserve
   all text and table cells, figure labels and explicit visual relations,
   instead of generating a question-specific summary.
   The current pilot uses documented `thinkingLevel=low` and a 4,096-token
   output cap. Truncation stops the run; it is not accepted as full text.
2. Complete responses are parsed into reading-order blocks: headings,
   paragraphs, lists, tables, figures and footers. Table headers/row widths
   are checked. These checks do not certify semantic fidelity or full
   coverage of the original page. Transcriptions need inspection.
3. OpenRouter **`z-ai/glm-5.3:free`** receives the question and all saved
   structured text, not images. If unavailable, the explicit free text-only
   alternative is **`nvidia/nemotron-3-ultra-550b-a55b:free`**. No paid
   fallback or free auto-router is used. Model availability was verified
   in OpenRouter's model catalog, but live capacity can still fail.
4. If an answer is obtained, Python checks answer JSON/citation IDs. A
   separate Gemini VLM request judges correctness (including omissions),
   completeness, faithfulness and citation support using the **original
   images** and evaluation-only reference. This avoids judging solely
   against potentially faulty transcriptions.

The default judge is Gemini 3.5 Flash-Lite; select
`--judge-model gemini-3.8-flash` explicitly if desired. It sees actual
generator text context as well as the original images. The judge differs
from the generator but shares a family with the transcriber, so correlated
errors remain possible. Ratings are custom
ordinal 0–2 judgments, not official computed Ragas metrics or calibrated
accuracy. Human annotation remains pending. Never infer full fidelity
from valid JSON or perfect judge ratings.

## Reuse and recovery

Files are stored in `data/results/transcribe-generate/query_<id>/<timestamp>/`:
`raw/` API responses, `transcriptions/<corpus_id>.json`, combined
`structured_pages.json`, final generation, checks, judge and report.
The page text is reusable across questions because transcription requests
contain no query-specific content. A later corpus-wide implementation
should key this cache by corpus ID, image hash, model and prompt version;
this pilot stores it inside one experiment directory for review.

```bash
uv run python scripts/transcribe_generate.py --resume data/results/transcribe-generate/query_0/REPLACE_TIMESTAMP
```

Resume reuses completed responses after prompt/image/source checks. Each
temporary Gemini HTTP 503 gets at most one retry. Other failures stop and
preserve work. A `RECITATION` response is preserved and never retried or
re-prompted: its page has no transcription and is explicitly marked unavailable.
Remaining pages may continue, but the result is labeled partial evidence
in `transcription_coverage.json`, not a complete ten-page comparison.
Client network errors are likewise recorded as missing without synthetic
API outputs or replacement text. A two-worker pool processes independent
remaining pages; successful cached pages and known missing pages are reused.
Other incomplete outputs and invalid tables require inspection,
not silent truncation or repair. No Modal GPU/deployment is created.

Google billing depends on the configured project; offered free tiers do
not prove this key's account tier. OpenRouter routes are explicitly free.
API keys and raw provider error bodies are not written to artifacts.

The initial 8,192-token/default-thinking attempt returned HTTP 503 and
then timed out before saving a page. A fresh low-thinking attempt was
started with separate artifacts. This change does not prove the root
cause of the service failure; all failed-run records are retained.

Sources: [Gemini image inputs](https://aistudio.google.com/docs/image-understanding),
[OpenRouter free models](https://openrouter.ai/collections/free-models/).

## Actual pilot outcome

Run `20261222T043659179416Z` completed seven transcriptions; 166/226
returned RECITATION, and 220 had a client network timeout. GLM returned
HTTP 400; free Nemotron 3 Ultra generated from the partial text context
in 6.00 seconds. Gemini 3.8 judging failed twice with 503. A Gemini 3.5
Flash-Lite fallback returned full marks but overlooked missing explicit
reference roles, so the raw scores are not trusted evidence of improvement.
This is not a matched full-ten-page experiment.

[中文結果與限制](../data/results/transcribe-generate/query_0/20261222T043659179416Z/review_zh.md)

## Explicit three-page retry

The user requested one unchanged-prompt retry of each missing page:

```bash
uv run python scripts/retry_transcription_pages.py --source data/results/transcribe-generate/query_0/20261222T043659179416Z
```

The new run preserves the old experiment, reuses seven successful texts,
and makes exactly one attempt per missing page without prompt changes or
substitute text. In `20261222T052815793461Z`, 166 and 220 failed with client
network errors; 226 returned HTTP 503. No new page text was recovered.
Nemotron generated a fresh answer from the same partial evidence, but it
still omitted reference components. Gemini judge full marks again
conflicted with actual omissions. No full-ten-page improvement is established.

[重試與逐項檢查](../data/results/transcribe-generate/query_0/20261222T052815793461Z/review_zh.md)

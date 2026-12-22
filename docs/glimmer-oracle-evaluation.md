# Qrels-positive evidence generation control

This control supplies **all pages with qrel score > 0** for one English Dev
query directly to the existing Glimmer Q4_K_M generator. It bypasses EVIE
and the reranker. Query 0 has ten such pages. Other queries are accepted
only if they have 1–10 positive pages; evidence is never silently truncated.

```bash
uv run modal run scripts/modal_glimmer_e2e.py --oracle-evidence --query-id 0
```

The same pinned model, vision projector, llama.cpp engine, generation
prompt, greedy settings and 144 DPI rendering are used as in the retrieved
evidence pilot. Pages are ordered by corpus_id. The generator receives
the question and images, not reference answers or relevance scores.
Only after generation completes does Python load the reference answer
and send it to a separate same-model judge request with the candidate
and images. This is a diagnostic control with privileged evidence, not
an end-to-end retrieval benchmark or deployable performance result.

The worker allocates one A100 80GB but does not load EVIE, the reranker,
or the document vector index for this control. It uses cached generation
weights. Startup is included in the separately labeled client time;
model generation time is also recorded. There is no excluded warmup,
and its timing must not be compared directly to warm E2E latency.
The ephemeral App stops at completion; llama-server is explicitly closed.
Cached Volumes persist without keeping a GPU active.

Artifacts are saved under
`data/results/glimmer-oracle/query_<id>/<UTC timestamp>/`:
images, hashed input manifest, generation, timing, structural checks,
evaluation-only reference, raw judge output and shutdown record.

## Evaluation

Python validates answer JSON and ensures structured citation IDs belong
to supplied evidence. This does not prove semantic correctness.
The LLM judge grades each dimension on an **ordinal 0–2 rubric**:

| Dimension | Meaning |
| --- | --- |
| correctness | Overall factual AND semantic agreement with the reference, penalizing errors and missing required facts; supported valid alternatives allowed |
| completeness | Requested facts/components and roles are covered |
| faithfulness | Claims are supported by the provided images |
| citation_support | The particular cited pages support associated claims |
| abstention_appropriateness | Missing evidence is handled appropriately; null if unassessable |

Scores must be nested under `scores`, integer 0/1/2 (not booleans),
with null allowed only for abstention. Invalid/truncated judgments are
unscored. There is at most one schema retry, saved separately, with raw
outputs preserved; no selection based on a preferred score.

These are same-model judgments, not independent human validation,
calibrated probabilities, percentages or corpus-level accuracy.
The `reference_correctness_with_coverage_v2` rubric follows the conceptual
scope of [Ragas AnswerCorrectness](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/answer_correctness/):
correctness includes factual agreement and semantic alignment, including
missing reference facts. Completeness intentionally overlaps and serves
as a separate diagnosis of omissions. The rationale must distinguish
incorrect statements from missing statements.

This implementation remains a **custom ordinal LLM rubric**, not Ragas's
actual weighted factual-F1 plus embedding-similarity calculation. Do not
label its 0–2 scores official Ragas scores or compare the numbers directly.
New judgments save the rubric version and full system prompt. Existing
pilot results retain their original prompts and scores; they have not
been rescored under v2.
Faithfulness is distinct from agreement with the reference. An answer
may reproduce evidence faithfully while answering the wrong question.
Positive-page coverage is 1 by construction and is not retrieval recall.
The judge's rationale and cited evidence still require spot-checking.

Compare answer quality against the retrieved-evidence run, where query 0
had zero positive-qrel pages in its final top ten. Better oracle quality
supports evidence selection as a bottleneck, but one question cannot
establish general model quality or isolate every causal factor.

# Direct images versus page-wise evidence extraction

```bash
uv run python scripts/gemini_evidence_pipeline.py --query-id 0
```

Uses the same verified ten qrels-positive PNGs from the oracle pilot,
Gemini 3.5 Flash-Lite, temperature 0, maximum 4,096 output tokens per call.
The selected question must belong to the existing English Dev split.
No reference answers or reference-specific component names are given to
generation or extraction. Qrels provide privileged evidence selection,
so this is a generation diagnostic, not deployable retrieval performance.

The matched arms are:

1. **Direct:** original question/prompt plus all ten images, freshly generated.
2. **Extract then synthesize:** ten separate one-page VLM requests extract
   subjects, stated roles, source quotes and corpus IDs relevant to the
   question. A separate text-only request consolidates these records into
   an answer with citations. It sees every extracted record, not the images.

Each complete run normally takes 14 API calls: one direct generation,
ten extractions, one synthesis, two judge calls. Processing is sequential
to limit rate pressure. A transient HTTP 503 is retried at most once per
request; failures are recorded. There is no retry for other HTTP statuses,
automatic model switch, Modal GPU allocation or background deployment.
Billing depends on the configured Google project; free-tier availability
does not establish that the actual key/project is on the free tier.

Both judges receive the same original ten images, question and reference,
plus one candidate, without an arm label. The versioned 0–2 rubric is the
same for both. It is same-model judging and has shown semantic failures
in earlier runs; raw scores must be accompanied by evidence review.
These are not computed official Ragas metrics or calibrated accuracy.

The extraction step is a model transformation, not verified OCR. It can
omit or invent facts and misquote evidence. Source-ID validation proves
only membership, not semantic support. Output and evidence review must
check whether synthesis preserves facts and whether cited images support
them. Actual human annotation remains pending.

This workflow changes prompting, intermediate representation and the
number of calls. A quality difference is not proof that page count alone
caused the original failure. One question is not an aggregate benchmark.

Results are stored under
`data/results/gemini-evidence-pipeline/query_<id>/<UTC timestamp>/`.
Every completed request is checkpointed, including raw usage/timing and
model identity. To resume after an interruption without repeating success:

```bash
uv run python scripts/gemini_evidence_pipeline.py --resume data/results/gemini-evidence-pipeline/query_0/REPLACE_TIMESTAMP
```

Prompt, image-hash and question/qrel consistency checks protect resumption.
Incomplete/truncated cached responses require inspection rather than silent
reuse or replacement. Successful recovery archives prior run errors.
Per-request time and token totals can be aggregated; resumed invocation
wall time is not full pipeline latency, and parallel execution was not measured.

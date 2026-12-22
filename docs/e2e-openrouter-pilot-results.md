# First OpenRouter E2E pilot: execution status

**Retrieval completed; generation and LLM judging blocked by free-provider availability. No answer-quality score or successful full E2E duration is claimed.**

| Requested model | Actual attempts | Result |
| --- | ---: | --- |
| Nemotron 3.5 Super VL free | 3 | HTTP 503 |
| Gemma 4 31B free (user-authorized comparison) | 2 | Upstream temporary HTTP 429 |
| Gemma 4 26B A4B free | 1 | Upstream temporary HTTP 429 |

No paid model fallbacks or Modal calls were made. The key quota check showed the daily free request quota was not exhausted; requests were not failing because the observed daily counter had run out.

## Local retrieval

Mac MPS, native BF16 ColQwen2, full 5,244 pages, exact FP32 MaxSim; five page images provided, no reranker. The query was freshly encoded and scored each run. This is not the EVIE+8B pipeline.

| Stage | First local run (s) | Second local run (s) |
| --- | ---: | ---: |
| Model loading | 22.064 | 7.372 |
| Question encoding | 2.434 | 1.656 |
| Full search including validation | 6.339 | 5.944 |
| Rendering and PDF checks | 0.204 | 0.205 |
| Elapsed before generation | 31.498 | 15.924 |

Top five corpus IDs: 472, 437, 446, 191, 394. No qrels-positive page in the top five (Recall@5=0 for this one query). An assistant visually inspected all five images: 437/446 are near duplicates from a different fuel-servicing context, while 191 contains partial shutdown evidence in the target PDF but lacks the full reference component list. This is a useful failure-analysis case, not an aggregate score.

The script saves images, source mappings, raw successful model output (when available), program checks, judge results, timings and a Markdown report. Human annotation is not completed; an assistant visual review is labeled separately.

Local output folders:

- `data/results/e2e-openrouter/colqwen2/query_0/20261221T060937734258Z`
- `data/results/e2e-openrouter/colqwen2/query_0/20261221T061427671945Z`

Run and resume instructions: [E2E guide](e2e-openrouter.md).

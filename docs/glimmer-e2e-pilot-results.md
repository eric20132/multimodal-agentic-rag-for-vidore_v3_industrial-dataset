# Single-A100 Glimmer E2E pilot results

One real Dev query completed on one NVIDIA A100-SXM4-80GB. EVIE FP16,
Qwen3-VL-Reranker-8B BF16, and Muse-Glimmer-30B Q4_K_M were resident on
the same GPU. Fresh exact search covered all 5,244 pages, reranked the
first 20, and supplied the final **10 PNG page images** to generation.

Run: `ap-57c2gGU2JCMa0HctmYdNVW`, query 0, artifacts:
[saved report](../data/results/glimmer-e2e/single-a100/query_0/20261221T073602709685Z/report.md).

| Warm-request measurement | Seconds |
| --- | ---: |
| Retrieval and reranking, backend | 9.443 |
| Glimmer generation, backend | 51.020 |
| First answer content at client | 33.158 |
| Complete answer at client | 62.791 |
| Complete answer plus evidence-image download | 63.541 |

These are a single warmed request, not a mean, P95, or concurrency test.
Initialization, an excluded full warmup, and the separate 39.609-second
judge call are excluded. Prompt KV reuse was disabled; measured cached
prompt tokens were zero. Index initialization took 52.421 seconds,
retrieval-model loading 21.927 seconds and generation-model loading 10.056
seconds; these are separate initialization measurements, not warm latency.
The post-generation GPU-memory snapshot was 44,721 MiB (43.67 GiB).
This is **not** a measured global peak.

## Quality assessment

The request succeeded technically, but the answer does not adequately
answer this benchmark question. It mostly describes aircraft refueling
equipment rather than the fire-training facility components in the
reference answer. This is one known difficult Dev example, not evidence
that all answers from this system will be poor.

- Program checks: generated JSON and structured citation IDs passed.
  Citation membership does not establish semantic support.
- Retrieval Recall@10 for this query: **0.0** against positive qrels.
  No labeled positive page was supplied. However, unjudged pages can
  contain useful evidence: corpus 178 describes the emergency switch's
  effect, and corpus 227 names a globe valve and the pneumatic system.
  Therefore this result cannot be attributed solely to missing evidence.
- Same-model LLM judge: a separate Glimmer request identified the wrong
  equipment focus and missing reference components. Its response put
  ratings at the JSON root instead of under `scores`, so
  `assessment_valid=false`; **do not treat its raw ratings as validated
  evaluation metrics**. Its unsupported-claims list also overstates the
  problem: some listed actions are visibly present in supplied pages.
- Assistant visual spot-check: corpus 178 supports the switch effect,
  but the candidate's purported quotation joins text incorrectly;
  corpus 424 supports a shutdown checklist, but does not explicitly
  establish the candidate's claimed throttle mechanism. Corpus 227
  contains useful facility-specific components omitted from the answer.
  See the [spot-check record](../data/results/glimmer-e2e/single-a100/query_0/20261221T073602709685Z/assistant_visual_review.md).
- Actual human annotation remains pending. Assistant inspection and a
  correlated self-judge are not independent human validation.

The next useful quality experiment is a small, fixed set of Dev questions,
with independent review, equipment/document ambiguity checks, and a
controlled generation run using known supporting pages. That separates
retrieval misses from generation failures. This pilot does not establish
production readiness or an overall generation accuracy score.

## Reproduce and self-host

From the project root, with the configured Modal client and existing index:

```bash
uv run modal run scripts/modal_glimmer_e2e.py --query-id 0
```

Change `--query-id` to another English Dev query to run a separate pilot.
Each invocation performs preparation, visual probe, warmup, measured
request, and same-model judging; the bill covers all compute stages.

The [entrypoint](../scripts/modal_glimmer_e2e.py) builds a pinned CUDA
llama.cpp image, downloads the original Glimmer Q4_K_M text weights and
required vision projector into a persistent Modal Volume, and starts
`llama-server` on container-local `127.0.0.1:8088`. Python supplies the ten
images through that local API. EVIE and the reranker use PyTorch in the
same container. This is self-hosted inference; no OpenRouter call is used.
Q4_K_M is a GGUF quantization format, not BF16 or a promise that every
tensor is exactly four bits. Full settings and pinned revisions are in
[the run guide](glimmer-e2e.md).

The successful App and earlier preparation/probe App were both observed
in `stopped` state with `tasks=0`. The llama-server child was explicitly
stopped. Persistent model/index Volumes remain; their retention does not
keep a GPU running. No persistent deployment was created.

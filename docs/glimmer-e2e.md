# Single-A100 self-hosted visual RAG pilot

Run one English Dev question through fresh EVIE encoding, exact search of all
5,244 pages, Qwen3-VL-Reranker-8B on the first 20 candidates, then send the
reranked first **10 page images** to Glimmer for a cited answer. All three
models remain on **one A100 80GB**. This is a bounded experiment, not a
persistent deployment. No OpenRouter calls or `.env` uploads are involved.

```bash
uv run modal run scripts/modal_glimmer_e2e.py --query-id 0
```

Requirements: configured Modal client, the existing complete EVIE index and
PDFs locally, and access to the existing named Modal index/model-cache Volumes.
The default query is a known difficult Dev example; one question is not an
aggregate answer-quality or latency benchmark. To test another existing Dev
question, explicitly change `--query-id`.

## Models and execution

- EVIE-4.5B: existing pinned revision, FP16, full 2048D token vectors.
- Qwen3-VL-Reranker-8B: existing pinned revision, BF16, top 20 pairs.
- Generator: `meta-models/Muse-Glimmer-30B-GGUF`, pinned revision
  `b44f1072cf75e918a1b82a3a17b45c4389b076e7`.
- Text weights: `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`.
- Vision weights: `mmproj-Muse-Glimmer-30B-Q4_K_M.gguf` (required).
- This is the original Glimmer 30B **Q4_K_M GGUF** release, not Glimmer 1.5,
  not BF16, and not the packed canonical INT4 format.
- Engine: CUDA llama.cpp, pinned commit
  `d0a75b311e636c2aee571ba7ef0b555a60370523`, compiled for SM80.
- No speculative drafter. Context budget 65,536, one parallel generation
  slot, output capped at 4,096 tokens, greedy decoding and low reasoning.
  These deterministic pilot settings differ from Meta's sampling recipe.

The worker has 4 CPU cores and 96 GiB system RAM. Document vectors remain
in host RAM and are transferred to CUDA in bounded batches. llama.cpp runs
as a child process serving only `127.0.0.1:8088`; Python sends the question,
source labels and base64 page images to its OpenAI-compatible streaming
API. Models are self-hosted inside your Modal container, not served by a
third-party inference API. Only final answer content is streamed/stored;
reasoning-channel content is not used as the first visible answer.

## Preparation and timing

CPU-only workers first download the two public GGUF files to a persistent
Volume and validate/pack existing per-page EVIE vectors into a contiguous
FP16 array. Checksums, page offsets and source fingerprints protect the
packed cache; packing does not compress or change embeddings. No A100 is
allocated during those tasks. Existing uploads and valid caches are reused.

On the A100, an image-heading probe checks basic visual input. All models
and the full index then load, followed by one excluded full E2E warmup.
The measured request recomputes question embeddings, all page scores,
reranking and generation. `cache_prompt=false` prevents reuse of the warmup
question's KV cache; warm model/index residency is not a cached-prompt test.
No saved ranking or answer is used. Reported
client latency is to receipt of final answer, with evidence-image downloads
recorded separately. Judge latency is excluded. GPU initialization/model
loading remain billable even though excluded from warm-request latency.

## Output and evaluation

Files are saved to
`data/results/glimmer-e2e/single-a100/query_<id>/<UTC timestamp>/`:

- `vision_probe.json`, `preparation.json`, `initialization_excluded.json`.
- `warmup_excluded.json`, `retrieval.json`, `images/*.png`.
- `generation.json`, `timing.json`, `checks.json`.
- `reference_evaluation_only.json`, `judge.json`, `shutdown.json`.
- `error.json` if any stage fails. No invented successful results.

Generator/retriever never receive reference answers or qrels. Program checks
validate answer structure and citation IDs within the ten supplied pages.
These do not establish actual citation support. A separate Glimmer call
sees the answer, same evidence images and reference, then provides a fixed
0–2 rubric. It is **same-model judging**, with correlated errors possible;
it is not independent validation. Invalid/truncated judgments are unscored.
Assistant visual reviews must be labeled as such; actual human review is
pending until a person reviews the answer and its cited evidence.

## Resource lifecycle

The App has `min_containers=0`, `max_containers=1`, `gpu="A100-80GB"`.
`finally` explicitly stops llama-server after the pilot, and the ephemeral
App stops when the local entrypoint finishes or fails. `@modal.exit()` also
terminates the child server. CPU preparation containers are single-use.
There is no `modal deploy`, background loop or recurring job. Named Volumes
remain for reuse; they do not keep GPUs running.

Check the actual App state after execution:

```bash
uv run modal app list --json
```

Confirm the pilot App is stopped with zero tasks. If a run is interrupted
and still running, stop that specific App ID with `modal app stop APP_ID`.

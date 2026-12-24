# Single-query retrieval latency, without generation

Dev query 0 was run twice through fresh EVIE query encoding on Modal, exact
MaxSim over all 5,244 page files on Mac MPS, local rendering of 20 candidate
pages, and Qwen3-VL-Reranker-8B on Modal. Both model workers used L40S.
Every trial recomputed embeddings, page scores and reranker scores. Stored
rankings were used only afterward to verify the new top 50, which matched.

| Stage | First request (seconds) | Repeated request (seconds) |
|---|---:|---:|
| EVIE query encoding RPC | 34.26 | 0.27 |
| Local disk-streamed exact search | 47.07 | 44.99 |
| PDF rendering | 0.70 | 0.63 |
| 8B reranking RPC | 51.12 | 6.26 |
| Total, including final sorting | 133.15 | 52.16 |

The first request includes worker scheduling/initialization. The repeated
request reused the model workers, but reread and rescored the complete index.
RPC times include network and remote work. Reranker body time alone was
6.55 seconds first and 4.73 seconds repeated.

Each search read 21,647,719,936 bytes (about 21.65 GB) of page vectors. The
repeated search spent 8.78 seconds reading, 27.57 seconds validating hashes,
shapes and vector norms, and 8.62 seconds in MaxSim; ranking took 0.005 seconds.
This prototype validates each page file on every query and does not keep a
resident server-side vector index. Its latency is not an intrinsic limit of
EVIE or a measurement of a deployed, optimized retrieval service.

Setup outside the query timers included metadata checks and 10.60 seconds of
model-cache preparation/checking. No generation was performed. Two repetitions
of one question do not establish production P50/P95 or concurrency behavior.
The Modal App completed and released its compute workers after the test.

Raw artifacts:
`data/results/query-latency/evie-qwen8b/query_0/20261220T062207125450Z/`.

Reproduce on the Mac with MPS and Modal configured:

```bash
uv run modal run scripts/benchmark_query_latency.py --query-id 0 --trials 2
```

This starts two model workers and incurs Modal compute usage. They can be
billable while waiting for local computation. The named model-cache Volumes
persist independently of the App's compute lifecycle.

## Local MPS search-only measurement

`scripts/benchmark_local_search.py --query-id 0` was run on the 16 GiB Mac,
using MPS and the cached EVIE question vector. It freshly read, validated and
scored all 5,244 pages without using Modal, cached rankings or cached scores.

| Stage | Seconds |
|---|---:|
| Read 21.65 GB of page vectors | 8.75 |
| Validate vectors and checksums | 25.40 |
| MPS MaxSim, including transfers | 8.18 |
| Total search, including ranking | 42.35 |

Index metadata checks and MPS initialization took 0.48 s outside the timer.
The resulting top 50 exactly matched the previous EVIE ranking for question 0;
all 10 labeled relevant pages occurred within the top 50, with the first at
rank 9. This is one question and one run, not a service latency distribution.

Fresh local EVIE query encoding and Qwen3-VL-Reranker-8B inference were **not
measured**. Neither model's weights are cached on the Mac. The 8B BF16 weights
alone occupy approximately 17.53 GB, exceeding this Mac's 16 GiB physical
memory before runtime allocations and other applications. MPS reports an
approximately 11.84 GiB recommended working set. No model downloads, memory
limit overrides or cloud calls were made. A quantized local pipeline would
be a separate experiment requiring compatibility and quality validation.

Raw report:
`data/results/query-latency/local-mps-search/query_0/20261221T035744323941Z.json`

## Single L40S: warm full retrieval

A single Modal L40S worker (4 CPU cores, 64 GiB host memory) held EVIE FP16
and Qwen3-VL-Reranker-8B BF16 on the same GPU. All 5,244 page vectors were
validated once and packed into resident host RAM (about 20.28 GiB). Exact
FP32 MaxSim used 16-page batches transferred to CUDA, with TF32 disabled and
explicit masking of padded document positions. No ANN or saved scores were
used. Candidate PDF rendering also ran on this worker.

The first complete query was warmup and excluded. The same Dev question 0
was then independently recomputed three times.

| Stage | Median seconds |
|---|---:|
| Fresh EVIE query encoding | 0.089 |
| Exact full-corpus CUDA search and sorting | 2.266 |
| Render 20 PDF pages | 0.243 |
| 8B rerank 20 query–image pairs | 4.249 |
| Backend total | 6.867 |
| Mac–Modal RPC total | 7.000 |

Individual RPC times: 7.175 s, 7.000 s, 6.972 s.
Peak CUDA allocated memory was 23.97 GiB; exactly one L40S was visible.
Both EVIE and reranked top-50 page IDs exactly matched their existing Dev
rankings in all three trials. This confirms the faster search implementation
preserved this question's ranking. It does not establish dataset-wide
numerical equivalence.

**Quality caveat:** this question's first judged relevant page after reranking
is rank 12, with zero relevant pages in the top 10. All 10 judged relevant
pages remain in the top 50. The timing measures returning the ranked pages,
not a guarantee of finding an answer in the first few results.

Upload, initial Volume reads/checks/packing, model loading and the first full
query were excluded. The successful run spent about 1,193 s preparing the
index and 15.40 s loading the models; two earlier setup attempts were aborted
while improving prefetch concurrency. These setup costs are not part of the
warm-query table. Unlike the earlier Mac + Modal experiment, this deployment
also removes per-query file reads and integrity checks and batches MaxSim;
the improvement cannot be attributed to GPU hardware alone.

This is one question repeated three times, not production P50/P95, a load
test, or a deployed HTTP frontend. Generation is excluded. Index/model
residency is required for this warm timing. The App completed after the test;
its persistent index and PDF Volume remains for reuse.

Reproduce (uses Modal credits; reuses the uploaded index):

```bash
uv run modal run scripts/modal_retrieval_latency.py --query-id 0 --trials 3
```

Raw summary:
`data/results/query-latency/single-l40s/query_0/20261221T042218327777Z/summary.json`

The three warm trial measurements are included in
[`reports/latency/single_l40s_query_0.json`](../reports/latency/single_l40s_query_0.json).

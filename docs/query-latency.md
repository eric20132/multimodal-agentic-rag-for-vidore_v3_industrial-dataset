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

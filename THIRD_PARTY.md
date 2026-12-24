# Third-party references and license boundaries

This repository depends on third-party datasets, models and software. Their
licenses and access conditions apply independently; consult the pinned upstream
revisions before reuse or deployment. No weights or PDF/page content are bundled.

The [MIT License](LICENSE) covers this project's original code and documentation;
it does not replace upstream licenses. Dataset attribution, applicable license
links and processing changes are documented in
[DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md). Scholarly references are in
[CITATIONS.bib](CITATIONS.bib).

ViDoRe-generated annotations, queries, qrels and related metadata use CC BY 4.0.
Original source documents and parsed Markdown instead retain their publishers'
terms; consult each document's `documents_metadata["license"]` entry. Other
dependencies and model assets must be used under their own upstream terms;
their inclusion in this reference table does not grant additional permissions.

| Resource | Upstream |
|---|---|
| ViDoRe v3 Industrial dataset | https://huggingface.co/datasets/vidore/vidore_v3_industrial |
| ViDoRe evaluator | https://github.com/illuin-tech/vidore-benchmark |
| EVIE implementation and models | https://github.com/Tencent/EVIE |
| BGE-M3 | https://huggingface.co/BAAI/bge-m3 |
| ColPali / ColQwen tooling | https://github.com/illuin-tech/colpali |
| Qwen3-VL-Reranker-8B | https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B |
| Qwen3-VL-Reranker-2B | https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B |
| Modal | https://modal.com/ |

Model revisions and runtime settings for the selected pipeline are recorded in
`reports/official/frozen_protocol.json`. The evaluator adapter downloads pinned
upstream source at runtime, verifies its checksum and executes it without edits.
That download is not included in the repository.

# ViDoRe v3 Industrial attribution

This independent benchmark uses **ViDoRe V3: Industrial reports**, published by
the [ViDoRe organization](https://huggingface.co/vidore). Credit for the dataset,
annotations and relevance judgments belongs to the ViDoRe creators and
contributors. This project is not an official ViDoRe release and does not imply
endorsement by the dataset authors or source-document publishers.

- Dataset: [vidore/vidore_v3_industrial](https://huggingface.co/datasets/vidore/vidore_v3_industrial).
- Evaluated revision: `233d20721f4deb392a09a86cca01761adbc91157`.
- Pinned dataset card:
  [README at the evaluated revision](https://huggingface.co/datasets/vidore/vidore_v3_industrial/blob/233d20721f4deb392a09a86cca01761adbc91157/README.md).
- Paper: António Loison et al. (2026),
  [ViDoRe V3: A Comprehensive Evaluation of Retrieval Augmented Generation in Complex Real-World Scenarios](https://arxiv.org/abs/2601.08620).
- Bibliographic entries: [CITATIONS.bib](CITATIONS.bib).

## Dataset license scope

According to the dataset's [license information](https://huggingface.co/datasets/vidore/vidore_v3_industrial#license-information):

| Material | Applicable terms |
|---|---|
| Dataset-generated annotations, queries, qrels and related metadata | [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) |
| Original source documents and parsed Markdown | Each source publisher's terms, recorded in the dataset's `documents_metadata["license"]` field |

CC BY 4.0 requires appropriate credit, a license link and an indication of
changes when sharing covered material. Retain applicable upstream notices.
The [full CC BY 4.0 legal text](https://creativecommons.org/licenses/by/4.0/legalcode.en)
governs that permission. The dataset's CC BY label does not apply a single
license to every underlying PDF or extracted passage.

## Processing performed by this project

The experiments select 283 English questions and create a fixed 226/57 split.
They extract native PDF text, optionally chunk it, render PDF pages as images,
compute embeddings and generate retrieval/reranking predictions. Qrels retain
their original relevance grades and are used for evaluation, not to reorder
model predictions. These transformations and experimental settings are recorded
in the repository's methods and frozen protocol.

The public release contains predicted rankings, numeric evaluation results,
query/corpus identifiers and experiment provenance. These are processed outputs,
not an unmodified copy of the original dataset. The release does not bundle
PDFs, page images, query text, reference answers, original qrels tables or
extracted document text. Reproduction downloads the pinned dataset from its
upstream source.

Upstream rights in dataset identifiers and dataset-derived metadata remain
subject to the applicable dataset terms. The MIT license for this project's
original code and documentation does not relicense third-party material.
Before redistributing document excerpts or adding a public demo that displays
pages, consult the relevant source-document license and preserve its notices.

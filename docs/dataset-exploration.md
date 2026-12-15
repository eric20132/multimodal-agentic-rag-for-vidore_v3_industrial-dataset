# Dataset exploration

This Phase 1 script inspects the local ViDoRe V3 Industrial snapshot. It does not
implement retrieval or measure model performance.

## Run

From the project root:

```bash
uv run python scripts/explore_dataset.py
```

To also export a corpus image:

```bash
uv run python scripts/explore_dataset.py --preview-corpus-id 166
```

The default output is `data/previews/corpus_166.png`. Use `--data-dir` to select
another local snapshot and `--output-dir` to change the preview directory.
Default paths resolve from the project root, regardless of the working directory.

## Read the code

Start with `main()` at the bottom, then follow these functions:

1. `print_overview`: table dimensions, schemas as column lists, and languages.
2. `validate_relationships`: non-null unique primary IDs and valid foreign IDs.
3. `report_english_coverage`: positive relevant-page counts per English query.
4. `validate_pdf_pages`: PDF readability and complete, unique zero-based page numbering.
5. `print_sample_mapping`: the first English question, reference answer, and PDF pages.
6. `export_corpus_image`: optional image decoding and PNG export.

Validation failures raise `ValueError` and stop the run. Unlike Python `assert`,
these checks also run with `python -O`. Importing the module performs no dataset I/O.
Image data is read only when a preview is requested.

## Data relationships and limits

`queries.query_id -> qrels.query_id`, then
`qrels.corpus_id -> corpus.corpus_id`, then
`corpus.doc_id -> documents_metadata.doc_id -> pdfs/<file_name>`.

A corpus row represents a PDF page; the page number is local to its document.
Qrels bounding boxes mark regions within a page. Coverage counts distinct pages
with `score > 0`; it does not establish the exact meaning of each score level.

Structural checks do not prove visual alignment for every page. During manual
exploration, corpus ID 166 was compared with `AFD-100607-009.pdf` at index 23
(the 24th physical page) and found to match. This is a single-page observation.
The script does not automatically compare page contents or verify snapshot hashes.

Queries, reference answers, and qrels are evaluation data. Do not index them as
document content or provide ground-truth answers to a retrieval/answering system.

## Focused tests

```bash
uv run python -m unittest discover -s tests -v
```

The tests use tiny synthetic tables and temporary PDFs; no dataset download is needed.

## Freeze English development and evaluation queries

```bash
uv run python scripts/split_queries.py
```

This creates `configs/industrial_english_split.json`, a small ID-only manifest
that should be committed to Git. The project split contains 226 development
queries and 57 final evaluation queries. It is not an official benchmark split.
Query 0, already inspected during exploration, is reserved for development.
Add any other manually inspected query IDs to the development-only reservation
before freezing the split. The current script assumes no other questions have
been manually inspected.

The algorithm sorts IDs, removes reserved development IDs, shuffles the rest
with a local `random.Random(42)`, fills the development set, then assigns the
remaining IDs to evaluation. The manifest is the authoritative assignment;
re-running identical inputs preserves it, while different output is rejected.
The ID hash fingerprints the English ID list, not the full dataset contents.
`configured_revision` records the intended snapshot, not a fresh revision check.

Use development queries for tuning and failure analysis. Keep evaluation
questions, answers, and judgments out of tuning until the final settings are
fixed. All 5,244 corpus pages remain searchable for both sets. This measures
held-out questions over the same corpus; documents and evidence pages may occur
in both sets. It does not measure generalization to unseen documents, and a
random question split does not guarantee semantic independence or balanced
question types. Future multilingual variants of a query must stay in the same
split as the original question.

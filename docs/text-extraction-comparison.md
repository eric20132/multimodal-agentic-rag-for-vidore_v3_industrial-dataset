# BGE-M3 text extraction comparison

Controlled comparison: only the page-text source changes. Both runs use the same
5,039 nonempty pages from 27 PDFs (5,244 total pages), 226 frozen English Dev queries,
BGE-M3 revision, MPS FP16 inference, normalized float32 CLS vectors, batch size 1,
8,192-token limit, and exact cosine search. Whole pages are encoded without truncation
or chunking. The original Dev query vectors are reused byte-for-byte.

Official Markdown is copied verbatim from the pinned local dataset, with no new OCR,
cleanup, query-dependent processing, or answer/qrels injection. Its page IDs and
PDF mappings match the native source. The 205 empty-text pages are identical in both sources.
The 57 held-out Eval questions remain unused.

In this run, changing only the text source changed mean Recall@10 by -1.04 percentage points and nDCG@10 by -0.0091.
The result does not support replacing native text with the raw official Markdown in this whole-page BGE-M3 configuration.

| K | Native Recall | Markdown Recall | Delta (pp) | Native nDCG | Markdown nDCG | Delta |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.1907 | 0.1893 | -0.14 | 0.3540 | 0.3606 | +0.0066 |
| 5 | 0.3948 | 0.3691 | -2.57 | 0.3886 | 0.3757 | -0.0129 |
| 10 | 0.4736 | 0.4633 | -1.04 | 0.4111 | 0.4021 | -0.0091 |
| 20 | 0.5559 | 0.5326 | -2.33 | 0.4387 | 0.4252 | -0.0134 |
| 50 | 0.6729 | 0.6663 | -0.66 | 0.4722 | 0.4642 | -0.0080 |

## Query-level results at K=10

- Recall improved for 21 questions, tied for 177, and declined for 28.
- No-hit questions: native 57, Markdown 57.
- Differences are descriptive Dev results; no statistical significance claim is made.
- Extraction quality cannot be inferred from Markdown formatting alone; OCR errors and redundant table headers can also affect embeddings.

## Table-tagged question breakdown

The query's original content_type tag defines these two disjoint groups; a question may also have other tags.

| Table tag | Questions | Native Recall@10 | Markdown Recall@10 | Native nDCG@10 | Markdown nDCG@10 |
|---|---:|---:|---:|---:|---:|
| No | 156 | 0.5218 | 0.5059 | 0.4323 | 0.4210 |
| Yes | 70 | 0.3663 | 0.3683 | 0.3640 | 0.3598 |

## Provenance and reproduction

- Split SHA256: `a78cf19479d911e6c962e4b71de47e62d4fad6e87db021a730128e75616e38df`.
- Official page export SHA256: `2f4fb9e1e4e4cc1831d9afe8b67075a671e4edc4747700d3d26b91741455beb5`.
- Scores use the original qrels, positive grades > 0, macro averages, and linear-gain nDCG.
- This is a whole-page text comparison; the prior chunked BGE-M3 run changes another variable and is not the extraction control.

```bash
uv run python scripts/prepare_official_markdown.py
uv run python scripts/embed_pages.py --device mps --input-dir data/processed/official_markdown --output-dir data/embeddings/bge-m3/official_markdown_pages
uv run python scripts/benchmark_text_source.py --split .vscode/configs/industrial_english_split.json
```

Results: `data/results/bge-m3-official-markdown/dev/` contains summaries, full top-50 rankings,
and per-query metrics/deltas. Original native-text and visual results are preserved.

"""Compare official Markdown against native text with unchanged whole-page BGE-M3."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from .benchmark_dense import compare_summaries
    from .search_bm25 import load_pages
    from .search_dense import DenseRetriever, load_vector_store
else:
    from benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from benchmark_dense import compare_summaries
    from search_bm25 import load_pages
    from search_dense import DenseRetriever, load_vector_store

ROOT = Path(__file__).resolve().parents[1]
ENCODER_KEYS = ["model_id", "revision", "device", "inference_dtype", "storage_dtype",
                "dimension", "pooling", "max_input_tokens", "truncation", "batch_size",
                "attention", "torch_version", "transformers_version"]


def load_query_cache(directory: Path, queries: pd.DataFrame) -> dict:
    """Reject reordered IDs, altered questions, and invalid cached query vectors."""
    rows = [json.loads(line) for line in (directory / "queries.jsonl").read_text().splitlines()]
    vectors = np.load(directory / "query_embeddings.npy", allow_pickle=False)
    if vectors.shape != (len(queries), 1024) or not np.isfinite(vectors).all():
        raise ValueError("Invalid cached query vectors")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Cached query vectors are not normalized")
    if len(rows) != len(queries) or [r["query_id"] for r in rows] != queries["query_id"].tolist():
        raise ValueError("Cached query IDs differ from the frozen Dev set")
    cache = {}
    for index, query in enumerate(queries.itertuples(index=False)):
        row = rows[index]
        if row["vector_row"] != index or row["query_sha256"] != hashlib.sha256(query.query.encode()).hexdigest():
            raise ValueError("Cached query identity or text changed")
        if query.query in cache:
            raise ValueError("Duplicate question text in query cache")
        cache[query.query] = (vectors[index], row["tokens_with_special"])
    return cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "configs/industrial_english_split.json")
    args = parser.parse_args()
    queries, judgments = load_dev_inputs(ROOT / "data/vidore_v3_industrial", args.split)
    split_hash = hashlib.sha256(args.split.read_bytes()).hexdigest()
    original = ROOT / "data/results/bge-m3/dev"
    baseline = json.loads((original / "summary.json").read_text())
    if baseline["split_manifest_sha256"] != split_hash or baseline["query_count"] != len(queries):
        raise ValueError("Baseline query split differs")
    native_index = ROOT / "data/embeddings/bge-m3/native_pages"
    native_manifest = json.loads((native_index / "manifest.json").read_text())
    if baseline["page_manifest_sha256"] != hashlib.sha256((native_index / "manifest.json").read_bytes()).hexdigest():
        raise ValueError("Native index changed since baseline evaluation")
    index = ROOT / "data/embeddings/bge-m3/official_markdown_pages"
    vectors, metadata, manifest = load_vector_store(index)
    for key in ENCODER_KEYS:
        if manifest["settings"][key] != native_manifest["settings"][key]:
            raise ValueError(f"Text source experiment changed encoder setting: {key}")
    pages = load_pages(ROOT / "data/processed/official_markdown")
    source = {page["corpus_id"]: page for page in pages}
    native_pages = {page["corpus_id"]: page for page in load_pages(ROOT / "data/processed/native_text")}
    indexed_ids = {page["corpus_id"] for page in metadata}
    if set(source) != set(native_pages):
        raise ValueError("Input page populations differ")
    for page in metadata:
        record = source[page["corpus_id"]]
        if page["text_sha256"] != hashlib.sha256(record["text"].encode()).hexdigest():
            raise ValueError("Official Markdown changed after encoding")
        if any(page[k] != record[k] for k in ["doc_id", "file_name", "page_number_in_doc"]):
            raise ValueError("Embedding page mapping differs from source")
    for cid, record in source.items():
        if any(record[k] != native_pages[cid][k] for k in ["doc_id", "file_name", "page_number_in_doc"]):
            raise ValueError("Native/official source page identity differs")
    nonempty_native = {cid for cid, page in native_pages.items() if page["text"].strip()}
    nonempty_official = {cid for cid, page in source.items() if page["text"].strip()}
    if indexed_ids != nonempty_native or indexed_ids != nonempty_official:
        raise ValueError("A controlled comparison requires identical nonempty page IDs")
    cache = load_query_cache(original, queries)
    retriever = DenseRetriever(vectors, metadata, source, lambda text: cache[text])
    runs, metrics = evaluate_queries(retriever, queries, judgments)
    report = {"retriever": "BAAI/bge-m3 whole-page dense + exact NumPy cosine on official Markdown",
              "model_revision": manifest["settings"]["revision"], "split": "development",
              "query_count": len(queries), "indexed_pages": len(metadata), "loaded_pages": len(source),
              "split_manifest_sha256": split_hash,
              "page_manifest_sha256": hashlib.sha256((index / "manifest.json").read_bytes()).hexdigest(),
              "parameters": baseline["parameters"], "conventions": baseline["conventions"],
              "input_source": "Pinned corpus.markdown copied verbatim; one full page per vector",
              "cached_query_vectors_sha256": hashlib.sha256((original / "query_embeddings.npy").read_bytes()).hexdigest(),
              "encoder_settings": manifest["settings"], "metrics_at_k": summarize_metrics(metrics),
              "timing_note": "Question vectors reused exactly from the native-text run; search timing excludes question encoding and is not an end-to-end latency comparison."}
    output = ROOT / "data/results/bge-m3-official-markdown/dev"
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    metrics.to_csv(output / "per_query_metrics.csv", index=False)
    with (output / "rankings.jsonl").open("w", encoding="utf-8") as stream:
        for run in runs:
            stream.write(json.dumps(run, ensure_ascii=False) + "\n")
    comparison = compare_summaries(baseline, report).rename(
        columns={"bm25": "pymupdf_native", "bge_m3": "official_markdown"})
    comparison.to_csv(output / "comparison.csv", index=False)
    old_metrics = pd.read_csv(original / "per_query_metrics.csv")
    if set(zip(old_metrics.query_id, old_metrics.k)) != set(zip(metrics.query_id, metrics.k)):
        raise ValueError("Baseline per-query coverage differs")
    paired = metrics.merge(old_metrics, on=["query_id", "k"], suffixes=("_markdown", "_native"), validate="one_to_one")
    for metric in ["precision", "recall", "reciprocal_rank", "ndcg"]:
        paired[f"{metric}_delta"] = paired[f"{metric}_markdown"] - paired[f"{metric}_native"]
    paired.to_csv(output / "per_query_comparison.csv", index=False)
    tags = pd.read_parquet(ROOT / "data/vidore_v3_industrial/queries",
                           columns=["query_id", "content_type"],
                           filters=[("query_id", "in", queries["query_id"].tolist())])
    tags["has_table_tag"] = tags["content_type"].apply(lambda values: "Table" in values)
    tagged = paired[paired.k == 10].merge(tags[["query_id", "has_table_tag"]],
                                         on="query_id", validate="one_to_one")
    subgroup_rows = []
    for has_table, group in tagged.groupby("has_table_tag"):
        subgroup_rows.append({"has_table_tag": bool(has_table), "queries": len(group),
                              **{column: float(group[column].mean()) for column in
                                 ["recall_native", "recall_markdown", "ndcg_native", "ndcg_markdown"]}})
    pd.DataFrame(subgroup_rows).to_csv(output / "table_query_comparison.csv", index=False)
    text_report = json.loads((ROOT / "data/processed/official_markdown/summary.json").read_text())
    lines = ["# BGE-M3 text extraction comparison", "",
             "Controlled comparison: only the page-text source changes. Both runs use the same",
             "5,039 nonempty pages from 27 PDFs (5,244 total pages), 226 frozen English Dev queries,",
             "BGE-M3 revision, MPS FP16 inference, normalized float32 CLS vectors, batch size 1,",
             "8,192-token limit, and exact cosine search. Whole pages are encoded without truncation",
             "or chunking. The original Dev query vectors are reused byte-for-byte.", "",
             "Official Markdown is copied verbatim from the pinned local dataset, with no new OCR,",
             "cleanup, query-dependent processing, or answer/qrels injection. Its page IDs and",
             "PDF mappings match the native source. The 205 empty-text pages are identical in both sources.",
             "The 57 held-out Eval questions remain unused.", "",
             f"In this run, changing only the text source changed mean Recall@10 by {(report['metrics_at_k']['10']['recall']-baseline['metrics_at_k']['10']['recall'])*100:+.2f} percentage points and nDCG@10 by {report['metrics_at_k']['10']['ndcg']-baseline['metrics_at_k']['10']['ndcg']:+.4f}.",
             "The result does not support replacing native text with the raw official Markdown in this whole-page BGE-M3 configuration.", "",
             "| K | Native Recall | Markdown Recall | Delta (pp) | Native nDCG | Markdown nDCG | Delta |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k in KS:
        old, new = baseline["metrics_at_k"][str(k)], report["metrics_at_k"][str(k)]
        lines.append(f"| {k} | {old['recall']:.4f} | {new['recall']:.4f} | {(new['recall']-old['recall'])*100:+.2f} | {old['ndcg']:.4f} | {new['ndcg']:.4f} | {new['ndcg']-old['ndcg']:+.4f} |")
    at10 = paired[paired.k == 10]
    delta = at10.recall_delta
    lines += ["", "## Query-level results at K=10", "",
              f"- Recall improved for {int((delta > 1e-12).sum())} questions, tied for {int((delta.abs() <= 1e-12).sum())}, and declined for {int((delta < -1e-12).sum())}.",
              f"- No-hit questions: native {baseline['metrics_at_k']['10']['queries_with_no_hits']}, Markdown {report['metrics_at_k']['10']['queries_with_no_hits']}.",
              "- Differences are descriptive Dev results; no statistical significance claim is made.",
              "- Extraction quality cannot be inferred from Markdown formatting alone; OCR errors and redundant table headers can also affect embeddings.", "",
              "## Table-tagged question breakdown", "",
              "The query's original content_type tag defines these two disjoint groups; a question may also have other tags.", "",
              "| Table tag | Questions | Native Recall@10 | Markdown Recall@10 | Native nDCG@10 | Markdown nDCG@10 |",
              "|---|---:|---:|---:|---:|---:|"]
    for group in subgroup_rows:
        label = "Yes" if group["has_table_tag"] else "No"
        lines.append(f"| {label} | {group['queries']} | {group['recall_native']:.4f} | {group['recall_markdown']:.4f} | {group['ndcg_native']:.4f} | {group['ndcg_markdown']:.4f} |")
    lines += ["",
              "## Provenance and reproduction", "",
              f"- Split SHA256: `{split_hash}`.",
              f"- Official page export SHA256: `{text_report['export_sha256']}`.",
              "- Scores use the original qrels, positive grades > 0, macro averages, and linear-gain nDCG.",
              "- This is a whole-page text comparison; the prior chunked BGE-M3 run changes another variable and is not the extraction control.", "",
              "```bash", "uv run python scripts/prepare_official_markdown.py",
              "uv run python scripts/embed_pages.py --device mps --input-dir data/processed/official_markdown --output-dir data/embeddings/bge-m3/official_markdown_pages",
              f"uv run python scripts/benchmark_text_source.py --split {args.split}", "```", "",
              "Results: `data/results/bge-m3-official-markdown/dev/` contains summaries, full top-50 rankings,",
              "and per-query metrics/deltas. Original native-text and visual results are preserved.", ""]
    (ROOT / "docs/text-extraction-comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print(comparison.to_string(index=False))
    print("Saved:", output)


if __name__ == "__main__":
    main()

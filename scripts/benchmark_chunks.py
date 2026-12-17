"""Evaluate token-window BGE-M3 retrieval with exact max-per-page aggregation."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

if __package__:
    from .benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from .benchmark_dense import compare_summaries
    from .search_bm25 import load_pages
    from .search_dense import load_vector_store
else:
    from benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from benchmark_dense import compare_summaries
    from search_bm25 import load_pages
    from search_dense import load_vector_store

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ChunkRetriever:
    """Score all chunks, then rank unique pages by each page's highest chunk score."""

    def __init__(self, vectors, chunks, source_pages, query_cache):
        self.vectors, self.chunks = vectors, chunks
        self.source_pages, self.query_cache = source_pages, query_cache
        ids = np.array([chunk["corpus_id"] for chunk in chunks])
        if not len(ids) or (ids[1:] < ids[:-1]).any():
            raise ValueError("Chunks must be grouped in ascending corpus ID order")
        self.page_ids, self.starts = np.unique(ids, return_index=True)
        self.ends = np.r_[self.starts[1:], len(chunks)]

    def search(self, query: str, top_k: int = 50) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query_vector = self.query_cache[query]
        if query_vector.shape != (self.vectors.shape[1],):
            raise ValueError("Cached query dimension differs")
        chunk_scores = self.vectors @ query_vector
        # Aggregate every chunk before top-K truncation; never take only K chunks.
        page_scores = np.maximum.reduceat(chunk_scores, self.starts)
        order = np.lexsort((self.page_ids, -page_scores))[:top_k]
        results = []
        for rank, page_index in enumerate(order, 1):
            start, end = self.starts[page_index], self.ends[page_index]
            best = start + int(np.argmax(chunk_scores[start:end]))
            chunk = self.chunks[best]
            source = self.source_pages[chunk["corpus_id"]]["text"]
            snippet = source[chunk["char_start"]:chunk["char_end"]]
            results.append({"rank": rank, "corpus_id": chunk["corpus_id"],
                            "score": float(page_scores[page_index]), "chunk_id": chunk["chunk_id"],
                            "doc_id": chunk["doc_id"], "file_name": chunk["file_name"],
                            "page_number_in_doc": chunk["page_number_in_doc"],
                            "token_start": chunk["token_start"], "token_end": chunk["token_end"],
                            "snippet": " ".join(snippet.split())[:240]})
        return results


def main() -> None:
    split_path = PROJECT_ROOT / "configs/industrial_english_split.json"
    queries, judgments = load_dev_inputs(PROJECT_ROOT / "data/vidore_v3_industrial", split_path)
    chunk_dir = PROJECT_ROOT / "data/embeddings/bge-m3/native_chunks_512_64"
    vectors, chunks, manifest = load_vector_store(chunk_dir, "chunks.jsonl", unique_pages=False)
    source = {page["corpus_id"]: page for page in load_pages(PROJECT_ROOT / "data/processed/native_text")}
    source_hashes = {cid: hashlib.sha256(page["text"].encode("utf-8")).hexdigest()
                     for cid, page in source.items() if page["text"].strip()}
    if set(source_hashes) != {chunk["corpus_id"] for chunk in chunks}:
        raise ValueError("Chunk index does not cover every nonempty page")
    for chunk in chunks:
        page = source[chunk["corpus_id"]]
        if chunk["text_sha256"] != source_hashes[chunk["corpus_id"]]:
            raise ValueError("Source text changed since chunk encoding")
        if any(chunk[key] != page[key] for key in ["doc_id", "file_name", "page_number_in_doc"]):
            raise ValueError("Chunk source identity differs")
        if not 0 <= chunk["char_start"] <= chunk["char_end"] <= len(page["text"]):
            raise ValueError("Chunk character offsets are invalid")

    full_dir = PROJECT_ROOT / "data/results/bge-m3/dev"
    full_summary = json.loads((full_dir / "summary.json").read_text())
    if full_summary["model_revision"] != manifest["settings"]["revision"]:
        raise ValueError("Cached questions and chunks use different models")
    if full_summary["page_manifest_sha256"] != manifest["settings"]["whole_page_manifest_sha256"]:
        raise ValueError("Chunks and cached questions reference different whole-page runs")
    for package in ["torch", "transformers"]:
        if full_summary["environment"][package] != manifest["settings"][f"{package}_version"]:
            raise ValueError("Cached query software versions differ")
    if full_summary["split_manifest_sha256"] != hashlib.sha256(split_path.read_bytes()).hexdigest():
        raise ValueError("Cached questions use another split")
    for key in ["dtype", "device", "pooling"]:
        chunk_key = "inference_dtype" if key == "dtype" else key
        if full_summary["parameters"][key] != manifest["settings"][chunk_key]:
            raise ValueError("Cached query inference settings differ")
    query_rows = [json.loads(line) for line in (full_dir / "queries.jsonl").read_text().splitlines()]
    query_vectors = np.load(full_dir / "query_embeddings.npy", allow_pickle=False)
    if query_vectors.shape != (len(queries), vectors.shape[1]) or not np.isfinite(query_vectors).all():
        raise ValueError("Invalid cached question vectors")
    if not np.allclose(np.linalg.norm(query_vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Cached questions are not unit normalized")
    if [row["vector_row"] for row in query_rows] != list(range(len(queries))):
        raise ValueError("Invalid cached question row order")
    if [row["query_id"] for row in query_rows] != queries["query_id"].tolist():
        raise ValueError("Cached question IDs differ from Dev")
    cache = {}
    for index, query in enumerate(queries.itertuples(index=False)):
        if query_rows[index]["query_sha256"] != hashlib.sha256(query.query.encode("utf-8")).hexdigest():
            raise ValueError("Cached question text changed")
        if query.query in cache:
            raise ValueError("Duplicate question text is ambiguous for this cache")
        cache[query.query] = query_vectors[index]
    retriever = ChunkRetriever(vectors, chunks, source, cache)
    print(f"Evaluating {len(queries)} cached Dev queries over {len(chunks)} chunks / {len(retriever.page_ids)} pages", flush=True)
    started = perf_counter()
    runs, metrics = evaluate_queries(retriever, queries, judgments)
    elapsed = perf_counter() - started
    times = pd.Series([run["search_ms"] for run in runs])
    report = {"retriever": "BGE-M3 token windows + exact max-per-page cosine",
              "model_revision": manifest["settings"]["revision"],
              "split": "development", "query_count": len(queries),
              "split_manifest_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
              "indexed_pages": len(retriever.page_ids), "indexed_chunks": len(chunks),
              "chunk_manifest_sha256": hashlib.sha256((chunk_dir / "manifest.json").read_bytes()).hexdigest(),
              "cached_query_vectors_sha256": hashlib.sha256((full_dir / "query_embeddings.npy").read_bytes()).hexdigest(),
              "parameters": {"max_input_tokens": 512, "overlap_content_tokens": 64,
                             "page_aggregation": "max over all chunks before top-K", "top_k": max(KS)},
              "conventions": full_summary["conventions"], "metrics_at_k": summarize_metrics(metrics),
              "timing": {"evaluation_seconds": elapsed, "lookup_p50_ms": float(times.quantile(0.5)),
                         "lookup_p95_ms": float(times.quantile(0.95)),
                         "scope": "Cached question vectors: lookup, page aggregation, sorting and snippets only; excludes query encoding. Not directly comparable to previous end-to-end search latency."}}
    output_dir = PROJECT_ROOT / "data/results/bge-m3-chunks-512-64/dev"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    metrics.to_csv(output_dir / "per_query_metrics.csv", index=False)
    with (output_dir / "rankings.jsonl").open("w", encoding="utf-8") as output:
        for run in runs:
            output.write(json.dumps(run, ensure_ascii=False) + "\n")
    comparisons = []
    for name, directory in [("bm25", PROJECT_ROOT / "data/results/bm25/dev"), ("full_page", full_dir)]:
        baseline = json.loads((directory / "summary.json").read_text())
        comparison = compare_summaries(baseline, report).rename(columns={"bm25": "baseline_value", "bge_m3": "chunk_value"})
        comparison.insert(0, "baseline", name)
        comparisons.append(comparison)
    comparison = pd.concat(comparisons, ignore_index=True)
    comparison.to_csv(output_dir / "comparison.csv", index=False)
    print(comparison.to_string(index=False))
    print("Saved:", output_dir)


if __name__ == "__main__":
    main()

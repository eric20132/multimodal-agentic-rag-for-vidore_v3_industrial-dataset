"""Inspect a fixed small visual corpus; never label pilot metrics as full benchmark results."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

if __package__:
    from .benchmark_chunks import ChunkRetriever
    from .evaluate_retrieval import score_ranking
    from .search_bm25 import BM25Retriever, load_pages
    from .search_dense import load_vector_store
    from .visual_retrieval import (INDEX_DIR, PROJECT_ROOT, REVISION, atomic_json, encode_multivector,
                                   load_encoder, maxsim_batch, padded_queries, reciprocal_rank_fusion,
                                   validate_multivector)
else:
    from benchmark_chunks import ChunkRetriever
    from evaluate_retrieval import score_ranking
    from search_bm25 import BM25Retriever, load_pages
    from search_dense import load_vector_store
    from visual_retrieval import (INDEX_DIR, PROJECT_ROOT, REVISION, atomic_json, encode_multivector,
                                  load_encoder, maxsim_batch, padded_queries, reciprocal_rank_fusion,
                                  validate_multivector)


def select_pilot(pages: list[dict], dev_ids: list[int], page_count: int,
                 query_count: int) -> tuple[list[dict], list[int]]:
    """Select by ID order only, without relevance judgments or observed performance."""
    if not 1 <= page_count <= len(pages) or not 1 <= query_count <= len(dev_ids):
        raise ValueError("Invalid pilot size")
    return sorted(pages, key=lambda page: page["corpus_id"])[:page_count], sorted(dev_ids)[:query_count]


def assess_pilot(ranked_ids: list[int], judgments: dict[int, int], candidates: set[int], k: int) -> dict:
    """Expose coverage ceilings and leave in-subset metrics undefined when no gold is present."""
    if not set(ranked_ids).issubset(candidates):
        raise ValueError("Pilot ranking contains pages outside its candidate corpus")
    positive = {cid: grade for cid, grade in judgments.items() if grade > 0}
    available = {cid: grade for cid, grade in positive.items() if cid in candidates}
    if not positive:
        raise ValueError("Pilot query has no positive judgments")
    return {"all_relevant_pages": len(positive), "relevant_pages_in_subset": len(available),
            "global_recall_ceiling_from_subset": len(available) / len(positive),
            "global_qrels_metrics": score_ranking(ranked_ids, judgments, k),
            "in_subset_metrics": score_ranking(ranked_ids, available, k) if available else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=100)
    parser.add_argument("--queries", type=int, default=10)
    args = parser.parse_args()
    state = json.loads((INDEX_DIR / "manifest.json").read_text())
    all_metadata = [json.loads(line) for line in (INDEX_DIR / "pages.jsonl").read_text().splitlines()]
    split_path = PROJECT_ROOT / "configs/industrial_english_split.json"
    split = json.loads(split_path.read_text())
    metadata, query_ids = select_pilot(all_metadata, split["dev_query_ids"], args.pages, args.queries)
    if state["completed_pages"] < args.pages:
        raise ValueError("Not enough visual pages encoded for this pilot")
    if set(query_ids) & set(split["eval_query_ids"]):
        raise ValueError("Pilot must not use Eval questions")
    candidates = {page["corpus_id"] for page in metadata}
    data_dir = PROJECT_ROOT / "data/vidore_v3_industrial"
    queries = pd.read_parquet(data_dir / "queries", columns=["query_id", "query", "language"],
                              filters=[("query_id", "in", query_ids)]).sort_values("query_id")
    if queries["query_id"].tolist() != query_ids or not queries["language"].str.lower().isin(["en", "english"]).all():
        raise ValueError("Pilot questions do not match the selected English Dev IDs")
    qrels = pd.read_parquet(data_dir / "qrels", columns=["query_id", "corpus_id", "score"],
                            filters=[("query_id", "in", query_ids)])
    judgments = {qid: dict(zip(group["corpus_id"], group["score"])) for qid, group in qrels.groupby("query_id")}
    output_dir = PROJECT_ROOT / f"data/results/colqwen2/pilot_{args.pages}_{args.queries}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_encoder()
    query_arrays = []
    query_started = perf_counter()
    for query in queries.itertuples(index=False):
        array = encode_multivector(model, processor, text=query.query)
        np.save(output_dir / f"query_{query.query_id}.npy", array)
        query_arrays.append(array)
    query_seconds = perf_counter() - query_started
    del model, processor
    gc.collect()
    torch.mps.empty_cache()
    tensor = padded_queries(query_arrays, "mps")
    matrix = np.empty((len(query_ids), len(metadata)), dtype=np.float32)
    for index, page in enumerate(metadata):
        array = np.load(INDEX_DIR / "pages" / f"{page['corpus_id']}.npy", allow_pickle=False)
        validate_multivector(array)
        matrix[:, index] = maxsim_batch(tensor, array)
    source = {page["corpus_id"]: page for page in load_pages(PROJECT_ROOT / "data/processed/native_text")}
    bm25 = BM25Retriever([source[page["corpus_id"]] for page in metadata])
    chunk_vectors, chunks, chunk_state = load_vector_store(
        PROJECT_ROOT / "data/embeddings/bge-m3/native_chunks_512_64", "chunks.jsonl", unique_pages=False)
    if chunk_state["settings"]["revision"] != "5617a9f61b028005a4858fdac845db406aefb181":
        raise ValueError("Unexpected BGE-M3 model revision")
    keep = [index for index, chunk in enumerate(chunks) if chunk["corpus_id"] in candidates]
    chunk_vectors, chunks = chunk_vectors[keep], [chunks[index] for index in keep]
    dense_dir = PROJECT_ROOT / "data/results/bge-m3/dev"
    cached_rows = [json.loads(line) for line in (dense_dir / "queries.jsonl").read_text().splitlines()]
    cached_vectors = np.load(dense_dir / "query_embeddings.npy", allow_pickle=False)
    rows_by_id = {row["query_id"]: row for row in cached_rows}
    cache = {}
    for query in queries.itertuples(index=False):
        row = rows_by_id[query.query_id]
        if row["query_sha256"] != hashlib.sha256(query.query.encode("utf-8")).hexdigest():
            raise ValueError("Cached text query changed")
        cache[query.query] = cached_vectors[row["vector_row"]]
    dense = ChunkRetriever(chunk_vectors, chunks, source, cache)
    ids = np.array([page["corpus_id"] for page in metadata])
    page_by_id = {page["corpus_id"]: page for page in metadata}
    records, table = [], []
    for row_index, query in enumerate(queries.itertuples(index=False)):
        order = np.lexsort((ids, -matrix[row_index]))[:50]
        visual = [{"rank": rank, **metadata[index], "score": float(matrix[row_index, index])}
                  for rank, index in enumerate(order, 1)]
        text = dense.search(query.query, 50)
        fused = reciprocal_rank_fusion([[hit["corpus_id"] for hit in text],
                                       [hit["corpus_id"] for hit in visual]], top_k=50)
        fusion = [{"rank": rank, **page_by_id[cid], "score": score}
                  for rank, (cid, score) in enumerate(fused, 1)]
        methods = {"bm25_subset": bm25.search(query.query, 50), "text_chunks_subset": text,
                   "colqwen_subset": visual, "text_colqwen_rrf_subset": fusion}
        for method, ranking in methods.items():
            metrics = assess_pilot([hit["corpus_id"] for hit in ranking], judgments[query.query_id], candidates, 5)
            records.append({"query_id": query.query_id, "query": query.query, "method": method,
                            "metrics_at_5": metrics, "results": ranking})
            local = metrics["in_subset_metrics"]
            table.append({"query_id": query.query_id, "method": method,
                          "relevant_in_subset": metrics["relevant_pages_in_subset"],
                          "all_relevant_pages": metrics["all_relevant_pages"],
                          "global_recall_ceiling": metrics["global_recall_ceiling_from_subset"],
                          "hits_at_5": metrics["global_qrels_metrics"]["hits"],
                          "recall_at_5_within_subset": local["recall"] if local else None,
                          "ndcg_at_5_within_subset": local["ndcg"] if local else None,
                          "top1_corpus_id": ranking[0]["corpus_id"] if ranking else None})
    pd.DataFrame(table).to_csv(output_dir / "per_query_comparison.csv", index=False)
    with (output_dir / "rankings.jsonl").open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {"scope": "Fixed-prefix small-corpus demonstration; NOT full benchmark scores",
               "selection": "First corpus IDs and first Dev IDs, chosen without qrels or performance",
               "page_ids": sorted(candidates), "query_ids": query_ids,
               "visual_searchable_pages": len(metadata), "text_searchable_pages": len(bm25.pages),
               "queries_with_gold_in_subset": sum(any(cid in candidates and grade > 0 for cid, grade in judgments[qid].items()) for qid in query_ids),
               "query_encoding_seconds": query_seconds, "visual_model_revision": REVISION,
               "split_manifest_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
               "limitations": "Most corpus pages are absent; in-subset metrics exclude unavailable gold and are undefined for questions with no gold in the subset. These scores cannot be compared with full 226-query benchmark scores."}
    atomic_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(table).to_string(index=False))
    print("Saved:", output_dir)


if __name__ == "__main__":
    main()

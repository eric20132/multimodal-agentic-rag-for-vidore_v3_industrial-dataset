"""Benchmark the unchanged page-level BM25 baseline on the frozen development set."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import pandas as pd

if __package__:
    from .evaluate_retrieval import score_ranking
    from .search_bm25 import B, EPSILON, K1, BM25Retriever, load_pages
else:
    from evaluate_retrieval import score_ranking
    from search_bm25 import B, EPSILON, K1, BM25Retriever, load_pages

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KS = (1, 5, 10, 20, 50)


def load_dev_inputs(data_dir: Path, split_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read only development questions and judgments, checking exact coverage."""
    split = json.loads(split_path.read_text(encoding="utf-8"))
    dev_ids, eval_ids = split["dev_query_ids"], split["eval_query_ids"]
    if not dev_ids or len(dev_ids) != len(set(dev_ids)) or set(dev_ids) & set(eval_ids):
        raise ValueError("Development IDs must be nonempty, unique, and disjoint from evaluation")
    filters = [("query_id", "in", dev_ids)]
    queries = pd.read_parquet(
        data_dir / "queries", columns=["query_id", "language", "query"], filters=filters
    )
    if not queries["query_id"].is_unique or set(queries["query_id"]) != set(dev_ids):
        raise ValueError("Questions do not exactly cover the frozen development IDs")
    if not queries["language"].str.lower().isin(["en", "english"]).all():
        raise ValueError("Development questions must be English")
    judgments = pd.read_parquet(
        data_dir / "qrels", columns=["query_id", "corpus_id", "score"], filters=filters
    )
    if judgments.isna().any().any() or judgments.duplicated(["query_id", "corpus_id"]).any():
        raise ValueError("Judgments contain nulls or duplicate query-page pairs")
    positive_ids = set(judgments.loc[judgments["score"] > 0, "query_id"])
    if positive_ids != set(dev_ids):
        raise ValueError("Every development query must have positive judgments")
    return queries.sort_values("query_id"), judgments


def evaluate_queries(retriever, queries: pd.DataFrame, judgments: pd.DataFrame,
                     ks: tuple[int, ...] = KS) -> tuple[list[dict], pd.DataFrame]:
    """Search once per question, then score prefixes of the same ranked list."""
    if not ks or any(k < 1 for k in ks):
        raise ValueError("Evaluation cutoffs must be positive")
    qrels_by_query = {
        query_id: dict(zip(group["corpus_id"], group["score"]))
        for query_id, group in judgments.groupby("query_id")
    }
    runs, rows = [], []
    for query in queries.itertuples(index=False):
        started = perf_counter()
        results = retriever.search(query.query, top_k=max(ks))
        search_ms = (perf_counter() - started) * 1000
        ranked_ids = [result["corpus_id"] for result in results]
        runs.append({"query_id": query.query_id, "query": query.query,
                     "search_ms": search_ms, "results": results})
        for k in ks:
            rows.append({"query_id": query.query_id, "search_ms": search_ms,
                         **score_ranking(ranked_ids, qrels_by_query[query.query_id], k)})
    return runs, pd.DataFrame(rows)


def summarize_metrics(metrics: pd.DataFrame) -> dict:
    """Macro-average query metrics; failed searches remain zero-valued rows."""
    summary = {}
    for k, group in metrics.groupby("k", sort=True):
        summary[str(k)] = {
            "query_count": len(group),
            "precision": float(group["precision"].mean()),
            "recall": float(group["recall"].mean()),
            "mrr": float(group["reciprocal_rank"].mean()),
            "ndcg": float(group["ndcg"].mean()),
            "queries_with_no_hits": int(group["hits"].eq(0).sum()),
        }
    return summary


def main() -> None:
    split_path = PROJECT_ROOT / "configs/industrial_english_split.json"
    queries, judgments = load_dev_inputs(PROJECT_ROOT / "data/vidore_v3_industrial", split_path)
    started = perf_counter()
    pages = load_pages(PROJECT_ROOT / "data/processed/native_text")
    load_seconds = perf_counter() - started
    started = perf_counter()
    retriever = BM25Retriever(pages)
    index_seconds = perf_counter() - started
    print(f"Built one index: {len(retriever.pages)} searchable pages; {len(queries)} development questions", flush=True)

    runs, metrics = evaluate_queries(retriever, queries, judgments)
    scores = summarize_metrics(metrics)
    search_times = pd.Series([run["search_ms"] for run in runs])
    report = {
        "retriever": "rank_bm25.BM25Okapi", "package_version": version("rank-bm25"),
        "split": "development", "query_count": len(queries),
        "split_manifest_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "loaded_pages": len(pages), "indexed_pages": len(retriever.pages),
        "parameters": {"k1": K1, "b": B, "epsilon": EPSILON, "top_k": max(KS)},
        "tokenizer": "NFKC + lowercase + [a-z0-9]+; no stemming or stopword removal",
        "conventions": {"aggregation": "macro average over all development queries",
                        "positive_grade": "> 0", "ndcg_gain": "linear grade",
                        "discount": "log2(rank + 1)", "unjudged_gain": 0},
        "timing": {"load_pages_seconds": load_seconds, "build_index_seconds": index_seconds,
                   "search_total_seconds": float(search_times.sum() / 1000),
                   "search_p50_ms": float(search_times.quantile(0.50)),
                   "search_p95_ms": float(search_times.quantile(0.95)),
                   "scope": "One sequential pass, no warmup; search includes query tokenization, scoring, sorting, and snippets; excludes qrels scoring and file I/O"},
        "environment": {"python": platform.python_version(), "system": platform.system(),
                        "machine": platform.machine()},
        "metrics_at_k": scores,
    }
    output_dir = PROJECT_ROOT / "data/results/bm25/dev"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    metrics.to_csv(output_dir / "per_query_metrics.csv", index=False)
    with (output_dir / "rankings.jsonl").open("w", encoding="utf-8") as output:
        for run in runs:
            output.write(json.dumps(run, ensure_ascii=False) + "\n")
    print("K    Precision   Recall      MRR       nDCG     No-hit queries")
    for k, score in scores.items():
        print(f"{k:<4} {score['precision']:.4f}      {score['recall']:.4f}     {score['mrr']:.4f}    {score['ndcg']:.4f}   {score['queries_with_no_hits']}")
    print(f"Search P50: {report['timing']['search_p50_ms']:.2f} ms | P95: {report['timing']['search_p95_ms']:.2f} ms")
    print("Saved:", output_dir)


if __name__ == "__main__":
    main()

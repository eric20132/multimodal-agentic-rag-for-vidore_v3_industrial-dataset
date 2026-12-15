"""Evaluate one saved development-query ranking against page-level qrels."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def score_ranking(ranked_ids: list[int], qrels: dict[int, int], k: int) -> dict:
    """Use score > 0 for hits, linear gains for nDCG, and zero gain for unjudged pages."""
    if k < 1 or len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("K must be positive and ranked page IDs must be unique")
    if any(grade < 0 for grade in qrels.values()):
        raise ValueError("Relevance grades must be non-negative")
    relevant = {cid for cid, grade in qrels.items() if grade > 0}
    if not relevant:
        raise ValueError("Query has no positively relevant pages")
    top_ids = ranked_ids[:k]
    hit_ranks = [rank for rank, cid in enumerate(top_ids, 1) if cid in relevant]
    dcg = sum(qrels.get(cid, 0) / math.log2(rank + 1) for rank, cid in enumerate(top_ids, 1))
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum(grade / math.log2(rank + 1) for rank, grade in enumerate(ideal, 1))
    return {
        "k": k,
        "relevant_pages": len(relevant),
        "retrieved_pages": len(top_ids),
        "hits": len(hit_ranks),
        "precision": len(hit_ranks) / k,
        "recall": len(hit_ranks) / len(relevant),
        "reciprocal_rank": 1 / hit_ranks[0] if hit_ranks else 0.0,
        "ndcg": dcg / idcg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PROJECT_ROOT / "data/results/bm25/query_0.json")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    run = json.loads(args.run.read_text(encoding="utf-8"))
    query_id = run["query_id"]
    split = json.loads((PROJECT_ROOT / "configs/industrial_english_split.json").read_text())
    if query_id not in split["dev_query_ids"] or query_id in split["eval_query_ids"]:
        raise ValueError("This evaluator currently accepts development queries only")
    if args.k > run["parameters"]["top_k"]:
        raise ValueError("Saved run requested fewer than K results; rerun search with a larger top-k")
    results = run["results"]
    if [hit["rank"] for hit in results] != list(range(1, len(results) + 1)):
        raise ValueError("Saved ranks must be consecutive and start at 1")

    judgments = pd.read_parquet(
        PROJECT_ROOT / "data/vidore_v3_industrial/qrels",
        columns=["query_id", "corpus_id", "score"],
        filters=[("query_id", "==", query_id)],
    )
    if judgments[["corpus_id", "score"]].isna().any().any() or not judgments["corpus_id"].is_unique:
        raise ValueError("Qrels contain null values or duplicate page judgments")
    qrels = dict(zip(judgments["corpus_id"], judgments["score"]))
    metrics = score_ranking([hit["corpus_id"] for hit in results], qrels, args.k)
    print(f"Query {query_id} | positive qrels: {metrics['relevant_pages']} pages")
    for hit in results[:args.k]:
        cid = hit["corpus_id"]
        grade = qrels.get(cid, 0)
        label = f"HIT (grade {grade})" if grade > 0 else "UNJUDGED (evaluated as 0)"
        print(f"Rank {hit['rank']} | corpus_id={cid} | {label}")
    for name in ["precision", "recall", "reciprocal_rank", "ndcg"]:
        print(f"{name}@{args.k}: {metrics[name]:.4f}")

    report = {
        "query_id": query_id,
        "retriever": run["retriever"],
        "source_run": args.run.name,
        "conventions": {"positive_grade": "> 0", "ndcg_gain": "linear grade",
                        "discount": "log2(rank + 1)", "unjudged_gain": 0},
        "metrics": metrics,
        "ranked_judgments": [
            {"rank": hit["rank"], "corpus_id": hit["corpus_id"],
             "grade": qrels.get(hit["corpus_id"], 0), "judged": hit["corpus_id"] in qrels}
            for hit in results[:args.k]
        ],
    }
    output_path = args.run.with_name(f"{args.run.stem}_metrics_at_{args.k}.json")
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()

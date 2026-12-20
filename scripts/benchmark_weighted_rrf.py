"""Compare a fixed text-weight grid using saved BGE-M3 and EVIE Dev rankings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from .evaluate_retrieval import score_ranking
    from .visual_retrieval import atomic_json, reciprocal_rank_fusion
else:
    from benchmark_bm25 import KS, evaluate_queries, load_dev_inputs, summarize_metrics
    from evaluate_retrieval import score_ranking
    from visual_retrieval import atomic_json, reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parents[1]
TEXT_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0)
TEXT = "bge-m3-chunks-512-64"
VISUAL = "evie-4.5b"
EQUAL = "bge-m3-evie-rrf"
OUTPUT = ROOT / "data/results/bge-m3-evie-weighted-rrf/dev"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(method, queries, judgments, split_hash, page_ids, conventions=None):
    """Verify source coverage and recompute source metrics before mixing rankings."""
    directory = ROOT / "data/results" / method / "dev"
    summary = json.loads((directory / "summary.json").read_text())
    if (summary["split_manifest_sha256"] != split_hash or summary["query_count"] != len(queries)
            or summary["split"] != "development"):
        raise ValueError(f"{method}: different query split")
    if conventions is not None and summary["conventions"] != conventions:
        raise ValueError(f"{method}: different metric definitions")
    runs = [json.loads(line) for line in (directory / "rankings.jsonl").read_text().splitlines()]
    by_id = {run["query_id"]: run for run in runs}
    if len(runs) != len(queries) or set(by_id) != set(queries.query_id):
        raise ValueError(f"{method}: incomplete or duplicate queries")
    qrels = {qid: dict(zip(group.corpus_id, group.score)) for qid, group in judgments.groupby("query_id")}
    metric_rows = []
    for query in queries.itertuples(index=False):
        run = by_id[query.query_id]
        if run["query"] != query.query:
            raise ValueError(f"{method}: different question text")
        results = run["results"]
        ids = [r["corpus_id"] for r in results]
        if ([r["rank"] for r in results] != list(range(1, 51))
                or len(set(ids)) != len(ids) or not set(ids) <= page_ids):
            raise ValueError(f"{method}: invalid top-50 page ranking")
        for k in KS:
            metric_rows.append({"query_id": query.query_id, **score_ranking(ids, qrels[query.query_id], k)})
    metrics = pd.DataFrame(metric_rows)
    recalculated = summarize_metrics(metrics)
    for k, values in recalculated.items():
        for name, value in values.items():
            np.testing.assert_allclose(value, summary["metrics_at_k"][k][name], atol=1e-12, rtol=0)
    provenance = {"summary_sha256": sha256(directory / "summary.json"),
                  "rankings_sha256": sha256(directory / "rankings.jsonl")}
    return summary, by_id, metrics, provenance


class SavedRetriever:
    def __init__(self, rankings):
        self.rankings = rankings

    def search(self, query, top_k=50):
        return self.rankings[query][:top_k]


def main():
    default_split = ROOT / "configs/industrial_english_split.json"
    if not default_split.exists():
        default_split = ROOT / ".vscode/configs/industrial_english_split.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=default_split)
    args = parser.parse_args()
    queries, judgments = load_dev_inputs(ROOT / "data/vidore_v3_industrial", args.split)
    if len(queries) != 226:
        raise ValueError("Expected the frozen 226 English Dev questions")
    split_hash = sha256(args.split)
    data = ROOT / "data/vidore_v3_industrial"
    pages = pd.read_parquet(data / "corpus", columns=["corpus_id", "doc_id", "page_number_in_doc"])
    documents = pd.read_parquet(data / "documents_metadata", columns=["doc_id", "file_name"])
    pages = pages.merge(documents, on="doc_id", how="left", validate="many_to_one")
    if len(pages) != 5244 or not pages.corpus_id.is_unique or pages.isna().any().any():
        raise ValueError("Full-corpus page mapping is invalid")
    page_by_id = {int(p.corpus_id): {"corpus_id": int(p.corpus_id), "doc_id": p.doc_id,
                  "file_name": p.file_name, "page_number_in_doc": int(p.page_number_in_doc)}
                  for p in pages.itertuples(index=False)}
    reports, sources, source_metrics, provenance = {}, {}, {}, {}
    for method in [VISUAL, TEXT, EQUAL]:
        expected = reports[VISUAL]["conventions"] if reports else None
        reports[method], sources[method], source_metrics[method], provenance[method] = load_run(
            method, queries, judgments, split_hash, set(page_by_id), expected)
    if reports[VISUAL]["indexed_pages"] != 5244 or reports[TEXT]["indexed_pages"] != 5039:
        raise ValueError("Expected full visual corpus and existing nonempty text corpus")
    fusion = reports[EQUAL]["fusion"]
    if fusion != {"method": "RRF", "smoothing": 60, "weights": "equal", "candidates_per_path": 50}:
        raise ValueError("Reference fusion settings differ")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames, grid, summary_rows, anchor_checks = {}, {}, [], {}
    for weight in TEXT_WEIGHTS:
        rankings = {}
        for query in queries.itertuples(index=False):
            text_ids = [r["corpus_id"] for r in sources[TEXT][query.query_id]["results"]]
            visual_ids = [r["corpus_id"] for r in sources[VISUAL][query.query_id]["results"]]
            combined = reciprocal_rank_fusion([text_ids, visual_ids], top_k=50,
                                               smoothing=60, weights=[weight, 1.0])
            expected = VISUAL if weight == 0 else EQUAL if weight == 1 else None
            if expected is not None:
                actual_ids = [cid for cid, _ in combined]
                reference = [r["corpus_id"] for r in sources[expected][query.query_id]["results"]]
                if actual_ids != reference:
                    raise ValueError(f"Weight {weight}: ranking does not reproduce {expected}")
            rankings[query.query] = [{"rank": rank, **page_by_id[cid], "score": value}
                                     for rank, (cid, value) in enumerate(combined, 1)]
        runs, metrics = evaluate_queries(SavedRetriever(rankings), queries, judgments)
        scores = summarize_metrics(metrics)
        if weight in (0, 1):
            expected = VISUAL if weight == 0 else EQUAL
            for k in scores:
                for name, value in scores[k].items():
                    np.testing.assert_allclose(value, reports[expected]["metrics_at_k"][k][name], atol=1e-12, rtol=0)
            anchor_checks[str(weight)] = f"All 226 top-50 rankings and metrics reproduce {expected}"
        tag = f"text_{weight:g}".replace(".", "p")
        directory = OUTPUT / tag
        directory.mkdir(exist_ok=True)
        (directory / "rankings.jsonl").write_text("".join(json.dumps(run) + "\n" for run in runs))
        metrics.to_csv(directory / "per_query_metrics.csv", index=False)
        grid[str(weight)] = scores
        frames[weight] = metrics
        for k, values in scores.items():
            summary_rows.append({"text_weight": weight, "visual_weight": 1.0, "k": int(k), **values})
        print(f"Text weight {weight:g}: Recall@10={scores['10']['recall']:.6f}, "
              f"MRR@10={scores['10']['mrr']:.6f}, nDCG@10={scores['10']['ndcg']:.6f}", flush=True)

    # This criterion is fixed in code before running the grid; Eval stays untouched.
    best = min(TEXT_WEIGHTS, key=lambda weight: (-grid[str(weight)]["10"]["ndcg"], weight))
    paired, baseline = [], frames[0.0].query("k == 10").set_index("query_id")
    for weight in TEXT_WEIGHTS:
        current = frames[weight].query("k == 10").set_index("query_id")
        for metric in ["recall", "ndcg", "reciprocal_rank"]:
            delta = current[metric] - baseline[metric]
            paired.append({"text_weight": weight, "metric": metric, "mean_delta": float(delta.mean()),
                           "wins": int((delta > 1e-12).sum()), "ties": int((delta.abs() <= 1e-12).sum()),
                           "losses": int((delta < -1e-12).sum())})
    pd.DataFrame(summary_rows).to_csv(OUTPUT / "summary.csv", index=False)
    pd.concat([frame.assign(text_weight=w) for w, frame in frames.items()]).to_csv(
        OUTPUT / "per_query_metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(OUTPUT / "paired_vs_evie.csv", index=False)
    qrels_bytes = judgments.sort_values(["query_id", "corpus_id"]).to_csv(index=False).encode()
    report = {"split": "development", "query_count": len(queries), "split_manifest_sha256": split_hash,
              "dev_qrels_sha256": hashlib.sha256(qrels_bytes).hexdigest(), "sources": provenance,
              "text_method": TEXT, "visual_method": VISUAL, "visual_weight": 1.0,
              "text_weights": list(TEXT_WEIGHTS), "smoothing": 60, "candidates_per_path": 50,
              "top_k": 50, "conventions": reports[VISUAL]["conventions"],
              "formula": "text_weight/(60+text_rank) + 1/(60+visual_rank); missing ranks contribute zero",
              "zero_weight_policy": "Inactive branch contributes neither scores nor candidates",
              "tie_break": "ascending corpus_id", "anchor_checks": anchor_checks,
              "metrics_by_text_weight": grid, "best_dev_text_weight_by_ndcg_at_10": best,
              "selection_rule": "Largest Dev nDCG@10; exact ties prefer the smaller text weight",
              "note": "Dev-only weight selection; no Eval questions or judgments used. Cached lookup timing is not online latency."}
    atomic_json(OUTPUT / "summary.json", report)

    lines = ["# Weighted BGE-M3 / EVIE rank fusion", "",
             "All 226 frozen English Dev queries use the existing top-50 BGE-M3 chunk rankings and "
             "top-50 EVIE rankings from full-corpus retrieval. No embeddings are regenerated, and "
             "no GPU, Modal, or external model API calls are made. The 57 Eval queries remain unused.", "",
             "EVIE weight is fixed at 1. Text weights are 0, 0.1, 0.25, 0.5, 1; RRF constant is 60.", "",
             "`score(page) = text_weight / (60 + text_rank) + 1 / (60 + EVIE_rank)`", "",
             "An absent page contributes zero for that branch. A zero-weight branch adds no candidates. "
             "Ties use ascending corpus ID. Page-level metrics use the existing linear-gain nDCG definitions.", "",
             "| Text weight | Recall@5 | Recall@10 | Recall@20 | Recall@50 | MRR@10 | nDCG@10 | No hits@10 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for weight in TEXT_WEIGHTS:
        s = grid[str(weight)]
        recalls = " | ".join(f"{s[str(k)]['recall']:.4f}" for k in [5, 10, 20, 50])
        lines.append(f"| {weight:g} | {recalls} | {s['10']['mrr']:.4f} | {s['10']['ndcg']:.4f} | "
                     f"{s['10']['queries_with_no_hits']} / 226 |")
    lines += ["", f"Best Dev nDCG@10 in this fixed grid: text weight **{best:g}**, EVIE weight **1**. "
              "This is a development selection result, not a held-out test result. Exact ties select the smaller text weight.", "",
              "For text weights up to 0.5, a text-only page scores at most `0.5/61`, below "
              "even EVIE rank 50's `1/110`. These settings therefore reorder the existing EVIE "
              "top 50 rather than adding new text-only candidates to that top 50. This explains "
              "their unchanged Recall@50; changes at smaller K measure ranking effects.", "",
              "## Query-level differences from EVIE alone", "",
              "| Text weight | Metric@10 | Mean delta | Wins | Ties | Losses |",
              "|---:|---|---:|---:|---:|---:|"]
    for row in paired:
        lines.append(f"| {row['text_weight']:g} | {row['metric']} | {row['mean_delta']:+.6f} | "
                     f"{row['wins']} | {row['ties']} | {row['losses']} |")
    lines += ["", "## Validation and limits", "",
              "- Source summaries were independently recomputed from the saved rankings and Dev qrels.",
              "- Weight 0 reproduces every EVIE top-50 ranking and all shared metrics exactly.",
              "- Weight 1 reproduces every existing equal-weight RRF top-50 ranking and all shared metrics exactly.",
              "- These comparisons describe means and paired counts; they do not establish statistical significance.",
              "- Candidate depth and RRF constant are fixed. This experiment covers only the listed weights and saved candidates.",
              "- Existing baseline outputs are preserved; source hashes and every weighted ranking are saved separately.", "",
              "## Reproduce", "", "```bash", "uv run python scripts/benchmark_weighted_rrf.py", "```", "",
              "Artifacts: `data/results/bge-m3-evie-weighted-rrf/dev/`. Each `text_*` directory contains "
              "its rankings and query metrics; aggregate CSVs and `summary.json` record the complete grid.", ""]
    path = ROOT / "docs/weighted-rrf.md"
    path.write_text("\n".join(lines))
    print(f"Best Dev text weight by nDCG@10: {best:g}; report: {path}")


if __name__ == "__main__":
    main()
